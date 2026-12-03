//! Relocatable WebAssembly object file writer (`.o` / Linking Convention v2)
//! compatible with `wasm-ld` and `rust-lld -flavor wasm`.

use forge_codegen::{CompiledFunction, LibCall, RelocKind, RelocTarget, Triple, UnwindInfo};
use forge_ir::{DataId, DataKind, FuncId, Linkage, ModuleDecls, Symbol};
use rustc_hash::FxHashMap;

use crate::abi::{WasmFuncType, align_up, libcall_sig, lower_sig};
use crate::encode::{
    ValType, patch_sleb32_padded5, patch_uleb32_padded5, sec, sleb32, uleb32, write_custom_section,
    write_section, write_str,
};

// Linking section v2 constants (WebAssembly Tool Conventions).
const LINKING_VERSION: u32 = 2;
const WASM_SEGMENT_INFO: u8 = 5;
const WASM_SYMBOL_TABLE: u8 = 8;

const SYMTAB_FUNCTION: u8 = 0;
const SYMTAB_DATA: u8 = 1;
const SYMTAB_GLOBAL: u8 = 2;
const SYMTAB_TABLE: u8 = 5;

const WASM_SYM_BINDING_WEAK: u32 = 0x01;
const WASM_SYM_BINDING_LOCAL: u32 = 0x02;
const WASM_SYM_VISIBILITY_HIDDEN: u32 = 0x04;
const WASM_SYM_UNDEFINED: u32 = 0x10;
const WASM_SYM_EXPLICIT_NAME: u32 = 0x40;
const WASM_SYM_NO_STRIP: u32 = 0x80;

// Relocation types.
const R_WASM_FUNCTION_INDEX_LEB: u8 = 0;
const R_WASM_TABLE_INDEX_SLEB: u8 = 1;
const R_WASM_TABLE_INDEX_I32: u8 = 2;
const R_WASM_MEMORY_ADDR_LEB: u8 = 3;
const R_WASM_MEMORY_ADDR_SLEB: u8 = 4;
const R_WASM_MEMORY_ADDR_I32: u8 = 5;
const R_WASM_TYPE_INDEX_LEB: u8 = 6;
const R_WASM_GLOBAL_INDEX_LEB: u8 = 7;
const R_WASM_TABLE_NUMBER_LEB: u8 = 20;

#[derive(Clone)]
enum SymEntry {
    Func { flags: u32, wasm_index: u32, name: Option<String> },
    DataDefined { flags: u32, name: String, seg_index: u32, offset: u32, size: u32 },
    DataUndefined { flags: u32, name: String },
    Global { flags: u32, wasm_index: u32 },
    Table { flags: u32, wasm_index: u32 },
}

#[derive(Copy, Clone)]
struct WasmReloc {
    kind: u8,
    offset: u32,
    index: u32,
    addend: Option<i32>,
}

struct SegInfo {
    name: String,
    p2align: u32,
    flags: u32,
    vaddr: u32,
    data_id: DataId,
}

fn linkage_flags(linkage: Linkage) -> u32 {
    match linkage {
        Linkage::Export => 0,
        Linkage::Hidden => WASM_SYM_VISIBILITY_HIDDEN,
        Linkage::Local => WASM_SYM_BINDING_LOCAL,
        Linkage::Weak => WASM_SYM_BINDING_WEAK,
        Linkage::Import => WASM_SYM_UNDEFINED,
        Linkage::WeakImport => WASM_SYM_UNDEFINED | WASM_SYM_BINDING_WEAK,
    }
}

/// Write a relocatable WebAssembly object file (`.o`) for `decls` and `funcs`.
pub fn write(
    _triple: &Triple,
    decls: &ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
) -> Result<Vec<u8>, String> {
    if !decls.ptr_32 {
        return Err("wasm32 requires 32-bit module pointers".into());
    }
    // 1. Scan functions & data to determine needed imports, features, and address-taken functions.
    let mut defined_func_pos: FxHashMap<FuncId, usize> = FxHashMap::default();
    for (i, &(fid, _)) in funcs.iter().enumerate() {
        defined_func_pos.insert(fid, i);
    }

    let mut uses_stack_pointer = false;
    let mut uses_indirect_table = false;
    let mut uses_simd = false;
    let mut ref_funcs: Vec<FuncId> = Vec::new();
    let mut ref_funcs_seen: FxHashMap<FuncId, ()> = FxHashMap::default();
    let mut ref_libcalls: Vec<LibCall> = Vec::new();
    let mut ref_libcalls_seen: FxHashMap<LibCall, ()> = FxHashMap::default();
    let mut ref_datas: Vec<DataId> = Vec::new();
    let mut ref_datas_seen: FxHashMap<DataId, ()> = FxHashMap::default();
    let mut addr_taken_funcs: Vec<FuncId> = Vec::new();
    let mut addr_taken_map: FxHashMap<FuncId, u32> = FxHashMap::default();

    let mut note_func = |fid: FuncId, addr_taken: bool| {
        if ref_funcs_seen.insert(fid, ()).is_none() {
            ref_funcs.push(fid);
        }
        if addr_taken && !addr_taken_map.contains_key(&fid) {
            let slot = (addr_taken_funcs.len() as u32) + 1; // slot 0 is reserved for null
            addr_taken_map.insert(fid, slot);
            addr_taken_funcs.push(fid);
        }
    };

    for &(_, ref cf) in funcs {
        if let UnwindInfo::Wasm { uses_stack_pointer: sp, uses_indirect_table: tbl, uses_simd: simd, .. } = &cf.unwind {
            uses_stack_pointer |= *sp;
            uses_indirect_table |= *tbl;
            uses_simd |= *simd;
        }
        for r in &cf.relocs {
            match r.target {
                RelocTarget::Func(fid) => {
                    note_func(fid, r.kind == RelocKind::WasmTableIndexSleb);
                }
                RelocTarget::Data(did) => {
                    if ref_datas_seen.insert(did, ()).is_none() {
                        ref_datas.push(did);
                    }
                }
                RelocTarget::LibCall(lc) => {
                    if let Some(fid) = decls.func_by_name(lc.symbol_name()) {
                        note_func(fid, false);
                    } else if ref_libcalls_seen.insert(lc, ()).is_none() {
                        ref_libcalls.push(lc);
                    }
                }
                RelocTarget::WasmStackPointer => uses_stack_pointer = true,
                RelocTarget::WasmIndirectTable => uses_indirect_table = true,
                RelocTarget::WasmType(_) => {}
            }
        }
    }

    // Collect defined data objects & scan their relocations.
    let mut defined_datas: Vec<DataId> = Vec::new();
    for (i, d) in decls.datas.iter().enumerate() {
        let did = DataId::new(i);
        if d.linkage.is_definition() {
            defined_datas.push(did);
            for rel in &d.relocs {
                match rel.target {
                    Symbol::Func(fid) => {
                        uses_indirect_table = true;
                        note_func(fid, true);
                    }
                    Symbol::Data(tdid) => {
                        if ref_datas_seen.insert(tdid, ()).is_none() {
                            ref_datas.push(tdid);
                        }
                    }
                }
            }
        }
    }

    // 2. Build deduplicated Type table.
    let mut types: Vec<WasmFuncType> = Vec::new();
    let mut type_map: FxHashMap<WasmFuncType, u32> = FxHashMap::default();
    let mut intern_type = |ft: WasmFuncType| -> u32 {
        if let Some(&idx) = type_map.get(&ft) {
            return idx;
        }
        let idx = types.len() as u32;
        type_map.insert(ft.clone(), idx);
        types.push(ft);
        idx
    };

    // 3. Assign Wasm function indices: imported functions first, then defined functions.
    let mut imported_funcs: Vec<(&str, &str, u32)> = Vec::new(); // (module, import name, type index)
    let mut func_wasm_idx: FxHashMap<FuncId, u32> = FxHashMap::default();
    let mut libcall_wasm_idx: FxHashMap<LibCall, u32> = FxHashMap::default();

    for &fid in &ref_funcs {
        if defined_func_pos.contains_key(&fid) {
            continue;
        }
        let fdecl = decls.func(fid);
        let tidx = intern_type(lower_sig(&fdecl.sig).map_err(|e| e.to_string())?.wasm_type);
        let widx = imported_funcs.len() as u32;
        func_wasm_idx.insert(fid, widx);
        let (module, name) = fdecl.wasm_import.as_ref()
            .map_or(("env", fdecl.name.as_str()), |import| (import.module.as_str(), import.name.as_str()));
        imported_funcs.push((module, name, tidx));
    }
    for &lc in &ref_libcalls {
        let tidx = intern_type(lower_sig(&libcall_sig(lc)).map_err(|e| e.to_string())?.wasm_type);
        let widx = imported_funcs.len() as u32;
        libcall_wasm_idx.insert(lc, widx);
        imported_funcs.push(("env", lc.symbol_name(), tidx));
    }

    let num_imported_funcs = imported_funcs.len() as u32;
    let mut defined_func_types: Vec<u32> = Vec::with_capacity(funcs.len());
    for (i, &(fid, ref cf)) in funcs.iter().enumerate() {
        let fdecl = decls.func(fid);
        let tidx = intern_type(lower_sig(&fdecl.sig).map_err(|e| e.to_string())?.wasm_type);
        defined_func_types.push(tidx);
        func_wasm_idx.insert(fid, num_imported_funcs + i as u32);
        if let UnwindInfo::Wasm { indirect_sigs, .. } = &cf.unwind {
            for sig in indirect_sigs {
                intern_type(lower_sig(sig).map_err(|e| e.to_string())?.wasm_type);
            }
        }
    }

    // 4. Layout Data segments (virtual offsets inside object) & build segment info.
    let mut segs: Vec<SegInfo> = Vec::with_capacity(defined_datas.len());
    let mut data_seg_idx: FxHashMap<DataId, u32> = FxHashMap::default();
    let mut data_vaddr_map: FxHashMap<DataId, u32> = FxHashMap::default();
    let mut cur_vaddr = 0u32;
    for &did in &defined_datas {
        let d = decls.data(did);
        let align = d.align.max(1).next_power_of_two();
        cur_vaddr = align_up(cur_vaddr, align);
        let seg_index = segs.len() as u32;
        data_seg_idx.insert(did, seg_index);
        data_vaddr_map.insert(did, cur_vaddr);
        let prefix = match d.kind {
            DataKind::ReadOnly => ".rodata.",
            DataKind::Zeroed => ".bss.",
            DataKind::Writable | DataKind::ThreadLocal | DataKind::MachOInitFuncs | DataKind::MachOConstInitFuncs => ".data.",
        };
        segs.push(SegInfo {
            name: format!("{prefix}{}", d.name),
            p2align: align.trailing_zeros(),
            flags: 0,
            vaddr: cur_vaddr,
            data_id: did,
        });
        cur_vaddr = cur_vaddr.wrapping_add(d.bytes.len() as u32);
    }

    // 5. Build WASM_SYMBOL_TABLE entries and symbol index lookup maps.
    let mut syms: Vec<SymEntry> = Vec::new();
    let mut func_sym_idx: FxHashMap<FuncId, u32> = FxHashMap::default();
    let mut libcall_sym_idx: FxHashMap<LibCall, u32> = FxHashMap::default();
    let mut data_sym_idx: FxHashMap<DataId, u32> = FxHashMap::default();

    // Defined functions.
    for &(fid, _) in funcs {
        let fdecl = decls.func(fid);
        let widx = func_wasm_idx[&fid];
        let sidx = syms.len() as u32;
        func_sym_idx.insert(fid, sidx);
        syms.push(SymEntry::Func {
            flags: linkage_flags(fdecl.linkage),
            wasm_index: widx,
            name: Some(fdecl.name.clone()),
        });
    }
    // Imported functions (from decls.funcs).
    for &fid in &ref_funcs {
        if func_sym_idx.contains_key(&fid) {
            continue;
        }
        let fdecl = decls.func(fid);
        let widx = func_wasm_idx[&fid];
        let sidx = syms.len() as u32;
        func_sym_idx.insert(fid, sidx);
        let (explicit_flag, name) = if fdecl.wasm_import.is_some() {
            (WASM_SYM_EXPLICIT_NAME, Some(fdecl.name.clone()))
        } else {
            (0, None)
        };
        let flags = linkage_flags(fdecl.linkage) | WASM_SYM_UNDEFINED | explicit_flag;
        syms.push(SymEntry::Func { flags, wasm_index: widx, name });
    }
    // Imported libcalls.
    for &lc in &ref_libcalls {
        let widx = libcall_wasm_idx[&lc];
        let sidx = syms.len() as u32;
        libcall_sym_idx.insert(lc, sidx);
        syms.push(SymEntry::Func {
            flags: WASM_SYM_UNDEFINED,
            wasm_index: widx,
            name: None,
        });
    }
    // Defined data objects.
    for (seg_idx, seg) in segs.iter().enumerate() {
        let did = seg.data_id;
        let d = decls.data(did);
        let sidx = syms.len() as u32;
        data_sym_idx.insert(did, sidx);
        syms.push(SymEntry::DataDefined {
            flags: linkage_flags(d.linkage),
            name: d.name.clone(),
            seg_index: seg_idx as u32,
            offset: 0,
            size: d.bytes.len() as u32,
        });
    }
    // Undefined (imported) data objects referenced by code or data.
    for &did in &ref_datas {
        if data_sym_idx.contains_key(&did) {
            continue;
        }
        let d = decls.data(did);
        let sidx = syms.len() as u32;
        data_sym_idx.insert(did, sidx);
        syms.push(SymEntry::DataUndefined {
            flags: linkage_flags(d.linkage) | WASM_SYM_UNDEFINED,
            name: d.name.clone(),
        });
    }
    // Special global `__stack_pointer`.
    let sp_sym_idx = if uses_stack_pointer {
        let sidx = syms.len() as u32;
        syms.push(SymEntry::Global { flags: WASM_SYM_UNDEFINED, wasm_index: 0 });
        Some(sidx)
    } else {
        None
    };
    // Special table `__indirect_function_table`.
    let table_sym_idx = if uses_indirect_table {
        let sidx = syms.len() as u32;
        syms.push(SymEntry::Table {
            flags: WASM_SYM_UNDEFINED | WASM_SYM_NO_STRIP,
            wasm_index: 0,
        });
        Some(sidx)
    } else {
        None
    };

    // 6. Encode Type section (id = 1).
    let mut type_payload = Vec::new();
    uleb32(&mut type_payload, types.len() as u32);
    for ft in &types {
        type_payload.push(0x60);
        uleb32(&mut type_payload, ft.params.len() as u32);
        for &p in &ft.params {
            type_payload.push(p as u8);
        }
        uleb32(&mut type_payload, ft.results.len() as u32);
        for &r in &ft.results {
            type_payload.push(r as u8);
        }
    }

    // 7. Encode Import section (id = 2).
    let num_imports = 1 // __linear_memory
        + usize::from(uses_stack_pointer)
        + usize::from(uses_indirect_table)
        + imported_funcs.len();
    let mut import_payload = Vec::new();
    uleb32(&mut import_payload, num_imports as u32);

    // Memory import: env.__linear_memory (min = 0).
    write_str(&mut import_payload, "env");
    write_str(&mut import_payload, "__linear_memory");
    import_payload.push(0x02); // memory
    import_payload.push(0x00); // limits: min only
    uleb32(&mut import_payload, 0);

    if uses_stack_pointer {
        write_str(&mut import_payload, "env");
        write_str(&mut import_payload, "__stack_pointer");
        import_payload.push(0x03); // global
        import_payload.push(ValType::I32 as u8);
        import_payload.push(0x01); // mutable
    }

    if uses_indirect_table {
        write_str(&mut import_payload, "env");
        write_str(&mut import_payload, "__indirect_function_table");
        import_payload.push(0x01); // table
        import_payload.push(0x70); // funcref
        import_payload.push(0x00); // limits: min only
        uleb32(&mut import_payload, (addr_taken_funcs.len() as u32) + 1);
    }

    for (module, name, tidx) in imported_funcs {
        write_str(&mut import_payload, module);
        write_str(&mut import_payload, name);
        import_payload.push(0x00); // func
        uleb32(&mut import_payload, tidx);
    }

    // 8. Encode Function section (id = 3).
    let mut func_payload = Vec::new();
    uleb32(&mut func_payload, defined_func_types.len() as u32);
    for &tidx in &defined_func_types {
        uleb32(&mut func_payload, tidx);
    }

    // 9. Encode Element section (id = 9) if any functions are address-taken.
    let mut elem_payload = Vec::new();
    if !addr_taken_funcs.is_empty() {
        uleb32(&mut elem_payload, 1); // 1 active segment
        elem_payload.push(0x00); // table 0, active
        elem_payload.push(0x41); // i32.const 1
        sleb32(&mut elem_payload, 1);
        elem_payload.push(0x0B); // end
        uleb32(&mut elem_payload, addr_taken_funcs.len() as u32);
        for &fid in &addr_taken_funcs {
            uleb32(&mut elem_payload, func_wasm_idx[&fid]);
        }
    }

    // 10. Encode DataCount section (id = 12) if any data segments exist.
    let mut datacount_payload = Vec::new();
    if !segs.is_empty() {
        uleb32(&mut datacount_payload, segs.len() as u32);
    }

    // 11. Encode Code section (id = 10) + collect reloc.CODE entries.
    let mut code_payload = Vec::new();
    let mut code_relocs: Vec<WasmReloc> = Vec::new();
    if !funcs.is_empty() {
        uleb32(&mut code_payload, funcs.len() as u32);
        for &(_, ref cf) in funcs {
            uleb32(&mut code_payload, cf.code.len() as u32);
            let body_base = code_payload.len();
            code_payload.extend_from_slice(&cf.code);

            let indirect_sigs = match &cf.unwind {
                UnwindInfo::Wasm { indirect_sigs, .. } => indirect_sigs.as_slice(),
                _ => &[],
            };

            for r in &cf.relocs {
                let abs_off = body_base + r.offset as usize;
                match r.kind {
                    RelocKind::WasmFunctionIndexLeb => {
                        let (sidx, widx) = match r.target {
                            RelocTarget::Func(fid) => (func_sym_idx[&fid], func_wasm_idx[&fid]),
                            RelocTarget::LibCall(lc) => {
                                if let Some(fid) = decls.func_by_name(lc.symbol_name()) {
                                    (func_sym_idx[&fid], func_wasm_idx[&fid])
                                } else {
                                    (libcall_sym_idx[&lc], libcall_wasm_idx[&lc])
                                }
                            }
                            other => return Err(format!("unexpected func reloc target {other:?}")),
                        };
                        patch_uleb32_padded5(&mut code_payload, abs_off, widx);
                        code_relocs.push(WasmReloc {
                            kind: R_WASM_FUNCTION_INDEX_LEB,
                            offset: abs_off as u32,
                            index: sidx,
                            addend: None,
                        });
                    }
                    RelocKind::WasmTableIndexSleb => {
                        let RelocTarget::Func(fid) = r.target else {
                            return Err(format!("unexpected table-index reloc target {:?}", r.target));
                        };
                        let sidx = func_sym_idx[&fid];
                        let elem_slot = addr_taken_map[&fid];
                        patch_sleb32_padded5(&mut code_payload, abs_off, elem_slot as i32);
                        code_relocs.push(WasmReloc {
                            kind: R_WASM_TABLE_INDEX_SLEB,
                            offset: abs_off as u32,
                            index: sidx,
                            addend: None,
                        });
                    }
                    RelocKind::WasmMemoryAddrLeb | RelocKind::WasmMemoryAddrSleb => {
                        let RelocTarget::Data(did) = r.target else {
                            return Err(format!("unexpected memory-addr reloc target {:?}", r.target));
                        };
                        let sidx = data_sym_idx[&did];
                        let base_vaddr = data_vaddr_map.get(&did).copied().unwrap_or(0);
                        let addend = r.addend as i32;
                        let patched = base_vaddr.wrapping_add(addend as u32);
                        let wkind = if r.kind == RelocKind::WasmMemoryAddrLeb {
                            patch_uleb32_padded5(&mut code_payload, abs_off, patched);
                            R_WASM_MEMORY_ADDR_LEB
                        } else {
                            patch_sleb32_padded5(&mut code_payload, abs_off, patched as i32);
                            R_WASM_MEMORY_ADDR_SLEB
                        };
                        code_relocs.push(WasmReloc {
                            kind: wkind,
                            offset: abs_off as u32,
                            index: sidx,
                            addend: Some(addend),
                        });
                    }
                    RelocKind::WasmTypeIndexLeb => {
                        let RelocTarget::WasmType(sig_local_idx) = r.target else {
                            return Err(format!("unexpected type reloc target {:?}", r.target));
                        };
                        let sig = &indirect_sigs[sig_local_idx as usize];
                        let tidx = type_map[&lower_sig(sig).map_err(|e| e.to_string())?.wasm_type];
                        patch_uleb32_padded5(&mut code_payload, abs_off, tidx);
                        code_relocs.push(WasmReloc {
                            kind: R_WASM_TYPE_INDEX_LEB,
                            offset: abs_off as u32,
                            index: tidx,
                            addend: None,
                        });
                    }
                    RelocKind::WasmGlobalIndexLeb => {
                        let sidx = sp_sym_idx.ok_or_else(|| "missing __stack_pointer symbol".to_string())?;
                        patch_uleb32_padded5(&mut code_payload, abs_off, 0);
                        code_relocs.push(WasmReloc {
                            kind: R_WASM_GLOBAL_INDEX_LEB,
                            offset: abs_off as u32,
                            index: sidx,
                            addend: None,
                        });
                    }
                    RelocKind::WasmTableNumberLeb => {
                        let sidx = table_sym_idx.ok_or_else(|| "missing __indirect_function_table symbol".to_string())?;
                        patch_uleb32_padded5(&mut code_payload, abs_off, 0);
                        code_relocs.push(WasmReloc {
                            kind: R_WASM_TABLE_NUMBER_LEB,
                            offset: abs_off as u32,
                            index: sidx,
                            addend: None,
                        });
                    }
                    other => return Err(format!("unsupported Wasm relocation kind {other:?}")),
                }
            }
        }
    }
    code_relocs.sort_by_key(|r| r.offset);

    // 12. Encode Data section (id = 11) + collect reloc.DATA entries.
    let mut data_payload = Vec::new();
    let mut data_relocs: Vec<WasmReloc> = Vec::new();
    if !segs.is_empty() {
        uleb32(&mut data_payload, segs.len() as u32);
        for seg in &segs {
            let d = decls.data(seg.data_id);
            data_payload.push(0x00); // active segment, memory 0
            data_payload.push(0x41); // i32.const vaddr
            sleb32(&mut data_payload, seg.vaddr as i32);
            data_payload.push(0x0B); // end
            uleb32(&mut data_payload, d.bytes.len() as u32);
            let seg_base = data_payload.len();
            data_payload.extend_from_slice(&d.bytes);

            for rel in &d.relocs {
                let abs_off = seg_base + rel.offset as usize;
                if abs_off + 4 > data_payload.len() {
                    return Err(format!("data reloc out of bounds in `{}` at offset {}", d.name, rel.offset));
                }
                match rel.target {
                    Symbol::Data(tdid) => {
                        let sidx = data_sym_idx[&tdid];
                        let base_vaddr = data_vaddr_map.get(&tdid).copied().unwrap_or(0);
                        let addend = rel.addend as i32;
                        let patched = base_vaddr.wrapping_add(addend as u32);
                        data_payload[abs_off..abs_off + 4].copy_from_slice(&patched.to_le_bytes());
                        data_relocs.push(WasmReloc {
                            kind: R_WASM_MEMORY_ADDR_I32,
                            offset: abs_off as u32,
                            index: sidx,
                            addend: Some(addend),
                        });
                    }
                    Symbol::Func(fid) => {
                        if rel.addend != 0 {
                            return Err(format!("wasm32 function-pointer relocation in `{}` has nonzero addend {}", d.name, rel.addend));
                        }
                        let sidx = func_sym_idx[&fid];
                        let elem_slot = addr_taken_map[&fid];
                        data_payload[abs_off..abs_off + 4].copy_from_slice(&elem_slot.to_le_bytes());
                        data_relocs.push(WasmReloc {
                            kind: R_WASM_TABLE_INDEX_I32,
                            offset: abs_off as u32,
                            index: sidx,
                            addend: None,
                        });
                    }
                }
            }
        }
    }
    data_relocs.sort_by_key(|r| r.offset);

    // 13. Assemble Wasm module binary, tracking 0-based section indices.
    let mut out = Vec::with_capacity(code_payload.len() + data_payload.len() + 256);
    out.extend_from_slice(b"\0asm\x01\x00\x00\x00");

    let mut sec_count = 0u32;

    if !types.is_empty() {
        write_section(&mut out, sec::TYPE, &type_payload);
        sec_count += 1;
    }
    write_section(&mut out, sec::IMPORT, &import_payload);
    sec_count += 1;

    if !defined_func_types.is_empty() {
        write_section(&mut out, sec::FUNCTION, &func_payload);
        sec_count += 1;
    }
    if !elem_payload.is_empty() {
        write_section(&mut out, sec::ELEMENT, &elem_payload);
        sec_count += 1;
    }
    if !datacount_payload.is_empty() {
        write_section(&mut out, sec::DATA_COUNT, &datacount_payload);
        sec_count += 1;
    }
    let code_sec_idx = sec_count;
    if !code_payload.is_empty() {
        write_section(&mut out, sec::CODE, &code_payload);
        sec_count += 1;
    }
    let data_sec_idx = sec_count;
    if !data_payload.is_empty() {
        write_section(&mut out, sec::DATA, &data_payload);
    }

    // 14. Custom section: 'linking' (v2).
    let mut linking = Vec::new();
    uleb32(&mut linking, LINKING_VERSION);

    // Subsection 8: WASM_SYMBOL_TABLE.
    if !syms.is_empty() {
        let mut symtab = Vec::new();
        uleb32(&mut symtab, syms.len() as u32);
        for sym in &syms {
            match sym {
                SymEntry::Func { flags, wasm_index, name } => {
                    symtab.push(SYMTAB_FUNCTION);
                    uleb32(&mut symtab, *flags);
                    uleb32(&mut symtab, *wasm_index);
                    if let Some(n) = name {
                        write_str(&mut symtab, n);
                    }
                }
                SymEntry::DataDefined { flags, name, seg_index, offset, size } => {
                    symtab.push(SYMTAB_DATA);
                    uleb32(&mut symtab, *flags);
                    write_str(&mut symtab, name);
                    uleb32(&mut symtab, *seg_index);
                    uleb32(&mut symtab, *offset);
                    uleb32(&mut symtab, *size);
                }
                SymEntry::DataUndefined { flags, name } => {
                    symtab.push(SYMTAB_DATA);
                    uleb32(&mut symtab, *flags);
                    write_str(&mut symtab, name);
                }
                SymEntry::Global { flags, wasm_index } => {
                    symtab.push(SYMTAB_GLOBAL);
                    uleb32(&mut symtab, *flags);
                    uleb32(&mut symtab, *wasm_index);
                }
                SymEntry::Table { flags, wasm_index } => {
                    symtab.push(SYMTAB_TABLE);
                    uleb32(&mut symtab, *flags);
                    uleb32(&mut symtab, *wasm_index);
                }
            }
        }
        linking.push(WASM_SYMBOL_TABLE);
        uleb32(&mut linking, symtab.len() as u32);
        linking.extend_from_slice(&symtab);
    }

    // Subsection 5: WASM_SEGMENT_INFO.
    if !segs.is_empty() {
        let mut seginfo = Vec::new();
        uleb32(&mut seginfo, segs.len() as u32);
        for seg in &segs {
            write_str(&mut seginfo, &seg.name);
            uleb32(&mut seginfo, seg.p2align);
            uleb32(&mut seginfo, seg.flags);
        }
        linking.push(WASM_SEGMENT_INFO);
        uleb32(&mut linking, seginfo.len() as u32);
        linking.extend_from_slice(&seginfo);
    }

    write_custom_section(&mut out, "linking", &linking);

    // 15. Custom sections: 'reloc.CODE' and 'reloc.DATA'.
    if !code_relocs.is_empty() {
        let body = encode_reloc_section(code_sec_idx, &code_relocs);
        write_custom_section(&mut out, "reloc.CODE", &body);
    }
    if !data_relocs.is_empty() {
        let body = encode_reloc_section(data_sec_idx, &data_relocs);
        write_custom_section(&mut out, "reloc.DATA", &body);
    }

    // 16. Custom section: 'target_features'.
    let mut features: Vec<&str> = vec![
        "bulk-memory",
        "call-indirect-overlong",
        "mutable-globals",
        "nontrapping-fptoint",
        "reference-types",
        "sign-ext",
    ];
    if uses_simd {
        features.push("simd128");
    }
    let mut tf = Vec::new();
    uleb32(&mut tf, features.len() as u32 + 2);
    // Forge lowers atomics to ordinary memory operations on wasm32.
    for feature in ["atomics", "shared-mem"] {
        tf.push(b'-');
        write_str(&mut tf, feature);
    }
    for feat in features {
        tf.push(b'+');
        write_str(&mut tf, feat);
    }
    write_custom_section(&mut out, "target_features", &tf);

    Ok(out)
}

fn encode_reloc_section(target_sec_idx: u32, relocs: &[WasmReloc]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(8 + relocs.len() * 8);
    uleb32(&mut buf, target_sec_idx);
    uleb32(&mut buf, relocs.len() as u32);
    for r in relocs {
        buf.push(r.kind);
        uleb32(&mut buf, r.offset);
        uleb32(&mut buf, r.index);
        if let Some(addend) = r.addend {
            sleb32(&mut buf, addend);
        }
    }
    buf
}
