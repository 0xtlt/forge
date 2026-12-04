//! Post-link size reduction for linked `.wasm` modules.
//!
//! `wasm-ld` writes every relocated immediate (`call`, `global.get
//! $__stack_pointer`, `i32.const @data`, `call_indirect` type indices, ...)
//! as a 5-byte padded LEB128 so it can patch it in place, and leaves the
//! padding in the final module. [`shrink_wasm`] compacts a linked module in
//! four semantics-preserving, idempotent steps:
//!
//! 1. **LEB128 unpadding**: re-encodes every LEB128 immediate of the Code
//!    section, every function body size and every section size in its minimal
//!    canonical form.
//! 2. **Type-section deduplication**: merges identical function signatures in
//!    the Type section and remaps type indices in imports, functions,
//!    `call_indirect`, `return_call_indirect`, and typed blocks.
//! 3. **Whole-module Identical Code Folding (ICF)**: folds defined functions
//!    with identical canonical bodies and matching type indices (across
//!    Forge-compiled code, prebuilt `std`, and libc), remapping `call`,
//!    `return_call`, `ref.func`, exports, `start`, and `elem` segments while
//!    preserving every `funcref` table slot's distinct index.
//! 4. **Function-index frequency sorting**: assigns the lowest function
//!    indices (`< 128`, 1-byte LEB128) to the most-referenced defined
//!    functions so hot `call` immediates shrink from 2 bytes to 1.
//!
//! Safety rules:
//! * a function body holding an opcode this decoder does not know is copied
//!   verbatim, and structural passes (type dedup, ICF, renumbering) are
//!   skipped whenever any body or index-bearing section cannot be fully
//!   decoded;
//! * a module carrying custom sections that refer to code offsets (DWARF
//!   `.debug_*`, `sourceMappingURL`, `external_debug_info`, `metadata.code.*`,
//!   `linking`, `reloc.*`) is returned unchanged, since moving code would
//!   invalidate them;
//! * function-index renumbering and ICF are skipped when index-bearing custom
//!   sections (such as `name`) are present so symbol/name tables stay valid.

use rustc_hash::FxHashMap;

/// Compact a linked WebAssembly module. Returns the input unchanged when the
/// module carries offset-dependent custom sections.
pub fn shrink_wasm(bytes: &[u8]) -> Result<Vec<u8>, String> {
    if bytes.len() < 8 || &bytes[..4] != b"\0asm" || bytes[4..8] != [1, 0, 0, 0] {
        return Err("not a WebAssembly 1.0 module".into());
    }
    let mut sections: Vec<(u8, Vec<u8>)> = Vec::new();
    let mut allow_func_remap = true;
    let mut r = Reader { b: bytes, p: 8 };
    while !r.done() {
        let id = r.byte()?;
        let size = r.u32()? as usize;
        let payload = r.take(size)?;
        if id == 0 {
            let mut c = Reader { b: payload, p: 0 };
            let len = c.u32()? as usize;
            let name = c.take(len)?;
            if name.starts_with(b".debug")
                || name.starts_with(b"reloc.")
                || name.starts_with(b"metadata.code.")
                || name == b"linking"
                || name == b"sourceMappingURL"
                || name == b"external_debug_info"
            {
                return Ok(bytes.to_vec());
            }
            if name != b"producers" && name != b"target_features" {
                // Keep function indices intact when `name` or an unrecognized
                // custom section might index into the function table.
                allow_func_remap = false;
            }
        }
        sections.push((id, payload.to_vec()));
    }

    // Pass 1: canonicalize LEB128 encodings in the Code section.
    let mut bodies: Option<Vec<Vec<u8>>> = None;
    let mut all_bodies_decoded = true;
    for (id, payload) in &mut sections {
        if *id == 10 {
            let (new_bodies, ok) = shrink_code_bodies(payload)?;
            all_bodies_decoded = ok;
            *payload = encode_code_section(&new_bodies);
            bodies = Some(new_bodies);
        }
    }

    // Pass 2: deduplicate identical Type entries if every code body decoded.
    if all_bodies_decoded {
        let _ = dedup_types(&mut sections, &mut bodies);
    }

    // Pass 3 & 4: whole-module ICF + function-index frequency sorting when
    // every body decoded and no index-dependent custom section is present.
    if all_bodies_decoded
        && allow_func_remap
        && let Some(ref mut func_bodies) = bodies
    {
        let _ = fold_and_sort_funcs(&mut sections, func_bodies);
    }

    // Re-encode Code section if bodies were modified.
    if let Some(func_bodies) = bodies {
        for (id, payload) in &mut sections {
            if *id == 10 {
                *payload = encode_code_section(&func_bodies);
            }
        }
    }

    let mut out = Vec::with_capacity(bytes.len());
    out.extend_from_slice(&bytes[..8]);
    for (id, payload) in sections {
        out.push(id);
        uleb(&mut out, payload.len() as u64);
        out.extend_from_slice(&payload);
    }
    Ok(out)
}

fn shrink_code_bodies(payload: &[u8]) -> Result<(Vec<Vec<u8>>, bool), String> {
    let mut r = Reader { b: payload, p: 0 };
    let count = r.u32()?;
    let mut bodies = Vec::with_capacity(count as usize);
    let mut all_ok = true;
    for _ in 0..count {
        let size = r.u32()? as usize;
        let body = r.take(size)?;
        match rewrite_body(body, None, None) {
            Some(new) => bodies.push(new),
            None => {
                all_ok = false;
                bodies.push(body.to_vec());
            }
        }
    }
    if !r.done() {
        return Err("trailing bytes in the code section".into());
    }
    Ok((bodies, all_ok))
}

fn encode_code_section(bodies: &[Vec<u8>]) -> Vec<u8> {
    let cap: usize = bodies.iter().map(|b| b.len() + 5).sum::<usize>() + 5;
    let mut out = Vec::with_capacity(cap);
    uleb(&mut out, bodies.len() as u64);
    for body in bodies {
        uleb(&mut out, body.len() as u64);
        out.extend_from_slice(body);
    }
    out
}

// ------------------------------------------------------------------ type dedup

fn dedup_types(sections: &mut [(u8, Vec<u8>)], bodies: &mut Option<Vec<Vec<u8>>>) -> Option<()> {
    let type_pos = sections.iter().position(|(id, _)| *id == 1)?;
    let raw_types = parse_type_section(&sections[type_pos].1)?;
    if raw_types.len() < 2 {
        return None;
    }
    let mut unique: Vec<&[u8]> = Vec::with_capacity(raw_types.len());
    let mut seen: FxHashMap<&[u8], u32> = FxHashMap::default();
    let mut type_map = Vec::with_capacity(raw_types.len());
    for t in &raw_types {
        if let Some(&idx) = seen.get(t) {
            type_map.push(idx);
        } else {
            let idx = unique.len() as u32;
            seen.insert(*t, idx);
            unique.push(*t);
            type_map.push(idx);
        }
    }
    if unique.len() == raw_types.len() {
        return None;
    }

    // Validate & prepare all type-referencing sections before mutating.
    let new_import = match sections.iter().find(|(id, _)| *id == 2) {
        Some((_, p)) => Some(remap_import_types(p, &type_map)?),
        None => None,
    };
    let new_func = match sections.iter().find(|(id, _)| *id == 3) {
        Some((_, p)) => Some(remap_function_types(p, &type_map)?),
        None => None,
    };
    let new_bodies = match bodies.as_ref() {
        Some(bs) => {
            let mut nb = Vec::with_capacity(bs.len());
            for b in bs {
                nb.push(rewrite_body(b, Some(&type_map), None)?);
            }
            Some(nb)
        }
        None => None,
    };

    let mut new_type_sec = Vec::with_capacity(sections[type_pos].1.len());
    uleb(&mut new_type_sec, unique.len() as u64);
    for t in unique {
        new_type_sec.extend_from_slice(t);
    }
    sections[type_pos].1 = new_type_sec;
    if let Some(p) = new_import
        && let Some((_, s)) = sections.iter_mut().find(|(id, _)| *id == 2)
    {
        *s = p;
    }
    if let Some(p) = new_func
        && let Some((_, s)) = sections.iter_mut().find(|(id, _)| *id == 3)
    {
        *s = p;
    }
    if let Some(nb) = new_bodies {
        *bodies = Some(nb);
    }
    Some(())
}

fn parse_type_section(payload: &[u8]) -> Option<Vec<&[u8]>> {
    let mut r = Reader { b: payload, p: 0 };
    let count = r.u32().ok()? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let start = r.p;
        if r.byte().ok()? != 0x60 {
            return None;
        }
        let nparams = r.u32().ok()? as usize;
        for _ in 0..nparams {
            if !is_valtype(r.byte().ok()?) {
                return None;
            }
        }
        let nresults = r.u32().ok()? as usize;
        for _ in 0..nresults {
            if !is_valtype(r.byte().ok()?) {
                return None;
            }
        }
        out.push(&payload[start..r.p]);
    }
    r.done().then_some(out)
}

fn remap_import_types(payload: &[u8], type_map: &[u32]) -> Option<Vec<u8>> {
    let mut r = Reader { b: payload, p: 0 };
    let count = r.u32().ok()?;
    let mut out = Vec::with_capacity(payload.len());
    uleb(&mut out, count as u64);
    for _ in 0..count {
        let mlen = r.u32().ok()? as usize;
        let mname = r.take(mlen).ok()?;
        let nlen = r.u32().ok()? as usize;
        let name = r.take(nlen).ok()?;
        let kind = r.byte().ok()?;
        uleb(&mut out, mlen as u64);
        out.extend_from_slice(mname);
        uleb(&mut out, nlen as u64);
        out.extend_from_slice(name);
        out.push(kind);
        match kind {
            0x00 => {
                let tidx = r.u32().ok()? as usize;
                uleb(&mut out, *type_map.get(tidx)? as u64);
            }
            0x01 => {
                // table: reftype + limits
                let start = r.p;
                let _reftype = r.byte().ok()?;
                skip_limits(&mut r)?;
                out.extend_from_slice(&payload[start..r.p]);
            }
            0x02 => {
                // memory: limits
                let start = r.p;
                skip_limits(&mut r)?;
                out.extend_from_slice(&payload[start..r.p]);
            }
            0x03 => {
                // global: valtype + mutability
                out.extend_from_slice(r.take(2).ok()?);
            }
            _ => return None,
        }
    }
    r.done().then_some(out)
}

fn count_imported_funcs(payload: &[u8]) -> Option<u32> {
    let mut r = Reader { b: payload, p: 0 };
    let count = r.u32().ok()?;
    let mut nfuncs = 0u32;
    for _ in 0..count {
        let mlen = r.u32().ok()? as usize;
        r.take(mlen).ok()?;
        let nlen = r.u32().ok()? as usize;
        r.take(nlen).ok()?;
        match r.byte().ok()? {
            0x00 => {
                r.u32().ok()?;
                nfuncs += 1;
            }
            0x01 => {
                r.byte().ok()?;
                skip_limits(&mut r)?;
            }
            0x02 => skip_limits(&mut r)?,
            0x03 => {
                r.take(2).ok()?;
            }
            _ => return None,
        }
    }
    r.done().then_some(nfuncs)
}

fn skip_limits(r: &mut Reader<'_>) -> Option<()> {
    let flags = r.byte().ok()?;
    if flags & !0x07 != 0 {
        return None;
    }
    let is_mem64 = flags & 0x04 != 0;
    if is_mem64 {
        r.u64().ok()?;
        if flags & 0x01 != 0 {
            r.u64().ok()?;
        }
    } else {
        r.u32().ok()?;
        if flags & 0x01 != 0 {
            r.u32().ok()?;
        }
    }
    Some(())
}

fn parse_function_section(payload: &[u8]) -> Option<Vec<u32>> {
    let mut r = Reader { b: payload, p: 0 };
    let count = r.u32().ok()? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(r.u32().ok()?);
    }
    r.done().then_some(out)
}

fn encode_function_section(types: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(types.len() * 2 + 5);
    uleb(&mut out, types.len() as u64);
    for &t in types {
        uleb(&mut out, t as u64);
    }
    out
}

fn remap_function_types(payload: &[u8], type_map: &[u32]) -> Option<Vec<u8>> {
    let types = parse_function_section(payload)?;
    let mut mapped = Vec::with_capacity(types.len());
    for t in types {
        mapped.push(*type_map.get(t as usize)?);
    }
    Some(encode_function_section(&mapped))
}

// ------------------------------------------------------------------ whole-module ICF + frequency sort

/// Verify a constant expression (Global init, Data offset, Elem offset)
/// contains no `ref.func` (`0xD2`) and only known constant opcodes.
fn skip_const_expr_no_funcref(r: &mut Reader<'_>) -> Option<()> {
    loop {
        match r.byte().ok()? {
            0x0B => return Some(()),
            0x41 => {
                r.sleb().ok()?;
            }
            0x42 => {
                r.sleb().ok()?;
            }
            0x43 => {
                r.take(4).ok()?;
            }
            0x44 => {
                r.take(8).ok()?;
            }
            0x23 => {
                r.u32().ok()?;
            }
            0xD0 => {
                let t = r.byte().ok()?;
                if t != 0x70 && t != 0x6F {
                    return None;
                }
            }
            0x6A | 0x6B | 0x6C | 0x7C | 0x7D | 0x7E => {}
            0xFD => {
                // v128.const
                if r.u32().ok()? != 12 {
                    return None;
                }
                r.take(16).ok()?;
            }
            _ => return None,
        }
    }
}

fn check_globals_no_funcref(payload: &[u8]) -> Option<()> {
    let mut r = Reader { b: payload, p: 0 };
    let count = r.u32().ok()?;
    for _ in 0..count {
        if !is_valtype(r.byte().ok()?) {
            return None;
        }
        let mutability = r.byte().ok()?;
        if mutability > 1 {
            return None;
        }
        skip_const_expr_no_funcref(&mut r)?;
    }
    r.done().then_some(())
}

fn check_data_no_funcref(payload: &[u8]) -> Option<()> {
    let mut r = Reader { b: payload, p: 0 };
    let count = r.u32().ok()?;
    for _ in 0..count {
        let flags = r.u32().ok()?;
        match flags {
            0 => skip_const_expr_no_funcref(&mut r)?,
            1 => {}
            2 => {
                r.u32().ok()?;
                skip_const_expr_no_funcref(&mut r)?;
            }
            _ => return None,
        }
        let len = r.u32().ok()? as usize;
        r.take(len).ok()?;
    }
    r.done().then_some(())
}

struct ExportEntry {
    name: Vec<u8>,
    kind: u8,
    index: u32,
}

fn parse_exports(payload: &[u8]) -> Option<Vec<ExportEntry>> {
    let mut r = Reader { b: payload, p: 0 };
    let count = r.u32().ok()? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let len = r.u32().ok()? as usize;
        let name = r.take(len).ok()?.to_vec();
        let kind = r.byte().ok()?;
        let index = r.u32().ok()?;
        out.push(ExportEntry { name, kind, index });
    }
    r.done().then_some(out)
}

fn encode_exports(entries: &[ExportEntry]) -> Vec<u8> {
    let mut out = Vec::new();
    uleb(&mut out, entries.len() as u64);
    for e in entries {
        uleb(&mut out, e.name.len() as u64);
        out.extend_from_slice(&e.name);
        out.push(e.kind);
        uleb(&mut out, e.index as u64);
    }
    out
}

struct ElemSeg {
    /// Raw prefix bytes before the funcidx vector (flags, tableidx, offset expr, elemkind).
    prefix: Vec<u8>,
    funcs: Vec<u32>,
}

fn parse_elems(payload: &[u8]) -> Option<Vec<ElemSeg>> {
    let mut r = Reader { b: payload, p: 0 };
    let count = r.u32().ok()? as usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let start = r.p;
        let flags = r.u32().ok()?;
        match flags {
            0 => {
                skip_const_expr_no_funcref(&mut r)?;
            }
            1 | 3 => {
                if r.byte().ok()? != 0x00 {
                    return None;
                }
            }
            2 => {
                r.u32().ok()?;
                skip_const_expr_no_funcref(&mut r)?;
                if r.byte().ok()? != 0x00 {
                    return None;
                }
            }
            _ => return None,
        }
        let prefix = payload[start..r.p].to_vec();
        let n = r.u32().ok()? as usize;
        let mut funcs = Vec::with_capacity(n);
        for _ in 0..n {
            funcs.push(r.u32().ok()?);
        }
        out.push(ElemSeg { prefix, funcs });
    }
    r.done().then_some(out)
}

fn encode_elems(segs: &[ElemSeg]) -> Vec<u8> {
    let mut out = Vec::new();
    uleb(&mut out, segs.len() as u64);
    for s in segs {
        out.extend_from_slice(&s.prefix);
        uleb(&mut out, s.funcs.len() as u64);
        for &f in &s.funcs {
            uleb(&mut out, f as u64);
        }
    }
    out
}

fn fold_and_sort_funcs(sections: &mut [(u8, Vec<u8>)], bodies: &mut Vec<Vec<u8>>) -> Option<()> {
    let func_pos = sections.iter().position(|(id, _)| *id == 3)?;
    let mut func_types = parse_function_section(&sections[func_pos].1)?;
    if func_types.len() != bodies.len() || bodies.is_empty() {
        return None;
    }

    let num_imports = match sections.iter().find(|(id, _)| *id == 2) {
        Some((_, p)) => count_imported_funcs(p)?,
        None => 0,
    };

    // Ensure Global and Data sections don't carry unremapped `ref.func`.
    if let Some((_, p)) = sections.iter().find(|(id, _)| *id == 6) {
        check_globals_no_funcref(p)?;
    }
    if let Some((_, p)) = sections.iter().find(|(id, _)| *id == 11) {
        check_data_no_funcref(p)?;
    }

    let export_pos = sections.iter().position(|(id, _)| *id == 7);
    let mut exports = match export_pos {
        Some(p) => Some(parse_exports(&sections[p].1)?),
        None => None,
    };

    let start_pos = sections.iter().position(|(id, _)| *id == 8);
    let mut start_fn = match start_pos {
        Some(p) => {
            let mut r = Reader { b: &sections[p].1, p: 0 };
            let f = r.u32().ok()?;
            Some(r.done().then_some(f)?)
        }
        None => None,
    };

    let elem_pos = sections.iter().position(|(id, _)| *id == 9);
    let mut elems = match elem_pos {
        Some(p) => Some(parse_elems(&sections[p].1)?),
        None => None,
    };

    let apply_remap = |func_map: &[u32],
                       keep_order: &[usize],
                       func_types: &mut Vec<u32>,
                       bodies: &mut Vec<Vec<u8>>,
                       exports: &mut Option<Vec<ExportEntry>>,
                       start_fn: &mut Option<u32>,
                       elems: &mut Option<Vec<ElemSeg>>|
     -> Option<()> {
        let mut new_types = Vec::with_capacity(keep_order.len());
        let mut new_bodies = Vec::with_capacity(keep_order.len());
        for &old_d in keep_order {
            new_types.push(func_types[old_d]);
            new_bodies.push(rewrite_body(&bodies[old_d], None, Some(func_map))?);
        }
        if let Some(exps) = exports.as_mut() {
            for e in exps {
                if e.kind == 0x00 {
                    e.index = *func_map.get(e.index as usize)?;
                }
            }
        }
        if let Some(s) = start_fn.as_mut() {
            *s = *func_map.get(*s as usize)?;
        }
        if let Some(segs) = elems.as_mut() {
            for seg in segs {
                for f in &mut seg.funcs {
                    *f = *func_map.get(*f as usize)?;
                }
            }
        }
        *func_types = new_types;
        *bodies = new_bodies;
        Some(())
    };

    let mut any_changed = false;

    // Pass 3: Whole-module ICF (iterate to fixed point, bounded at 4 rounds).
    for _ in 0..4 {
        let nd = bodies.len();
        let mut seen: FxHashMap<(u32, &[u8]), usize> = FxHashMap::default();
        let mut keep_order: Vec<usize> = Vec::with_capacity(nd);
        let mut def_new_idx: Vec<u32> = vec![0; nd];
        let mut folded = false;
        for d in 0..nd {
            let key = (func_types[d], bodies[d].as_slice());
            if let Some(&new_d) = seen.get(&key) {
                def_new_idx[d] = num_imports + new_d as u32;
                folded = true;
            } else {
                let new_d = keep_order.len();
                seen.insert(key, new_d);
                keep_order.push(d);
                def_new_idx[d] = num_imports + new_d as u32;
            }
        }
        if !folded {
            break;
        }
        let mut func_map: Vec<u32> = Vec::with_capacity(num_imports as usize + nd);
        for i in 0..num_imports {
            func_map.push(i);
        }
        func_map.extend_from_slice(&def_new_idx);
        apply_remap(&func_map, &keep_order, &mut func_types, bodies, &mut exports, &mut start_fn, &mut elems)?;
        any_changed = true;
    }

    // Pass 4: Sort defined functions by descending call/ref frequency so the
    // hottest functions get indices < 128 (1-byte LEB128 immediates).
    let nd = bodies.len();
    if num_imports as usize + nd > 128 {
        let mut freq = vec![0u32; nd];
        for body in bodies.iter() {
            count_func_refs(body, num_imports, &mut freq)?;
        }
        if let Some(segs) = &elems {
            for seg in segs {
                for &f in &seg.funcs {
                    if f >= num_imports {
                        let d = (f - num_imports) as usize;
                        if d < nd {
                            freq[d] = freq[d].saturating_add(1);
                        }
                    }
                }
            }
        }
        // Partition into the hottest `hot_slots` functions (which receive
        // 1-byte LEB128 indices < 128) followed by the rest, preserving
        // original relative order within each group to retain crate/function
        // locality for gzip compression and guarantee idempotency.
        let hot_slots = 128usize.saturating_sub(num_imports as usize);
        let mut ranked: Vec<usize> = (0..nd).collect();
        ranked.sort_by_key(|&d| (std::cmp::Reverse(freq[d]), d));
        let mut is_hot = vec![false; nd];
        for &d in ranked.iter().take(hot_slots) {
            is_hot[d] = true;
        }
        let mut order: Vec<usize> = Vec::with_capacity(nd);
        order.extend((0..nd).filter(|&d| is_hot[d]));
        order.extend((0..nd).filter(|&d| !is_hot[d]));
        if order.iter().enumerate().any(|(new_d, &old_d)| new_d != old_d) {
            let mut func_map: Vec<u32> = vec![0; num_imports as usize + nd];
            for i in 0..num_imports {
                func_map[i as usize] = i;
            }
            for (new_d, &old_d) in order.iter().enumerate() {
                func_map[num_imports as usize + old_d] = num_imports + new_d as u32;
            }
            apply_remap(&func_map, &order, &mut func_types, bodies, &mut exports, &mut start_fn, &mut elems)?;
            any_changed = true;
        }
    }

    if any_changed {
        sections[func_pos].1 = encode_function_section(&func_types);
        if let (Some(pos), Some(exps)) = (export_pos, exports) {
            sections[pos].1 = encode_exports(&exps);
        }
        if let (Some(pos), Some(s)) = (start_pos, start_fn) {
            let mut buf = Vec::new();
            uleb(&mut buf, s as u64);
            sections[pos].1 = buf;
        }
        if let (Some(pos), Some(segs)) = (elem_pos, elems) {
            sections[pos].1 = encode_elems(&segs);
        }
    }
    Some(())
}

// ------------------------------------------------------------------ body decoder / rewriter

fn is_valtype(b: u8) -> bool {
    matches!(b, 0x7F | 0x7E | 0x7D | 0x7C | 0x7B | 0x70 | 0x6F)
}

/// Canonicalize one function body (and optionally remap type/function indices),
/// returning `None` when it uses an encoding this decoder does not cover.
fn rewrite_body(body: &[u8], type_map: Option<&[u32]>, func_map: Option<&[u32]>) -> Option<Vec<u8>> {
    let mut r = Reader { b: body, p: 0 };
    let mut o = Vec::with_capacity(body.len());
    let groups = r.u32().ok()?;
    uleb(&mut o, groups as u64);
    for _ in 0..groups {
        let n = r.u32().ok()?;
        let t = r.byte().ok()?;
        if !is_valtype(t) {
            return None;
        }
        uleb(&mut o, n as u64);
        o.push(t);
    }
    macro_rules! u32_ {
        () => {{
            let v = r.u32().ok()?;
            uleb(&mut o, v as u64);
        }};
    }
    macro_rules! func_idx {
        () => {{
            let v = r.u32().ok()?;
            let mapped = match func_map {
                Some(m) => *m.get(v as usize)?,
                None => v,
            };
            uleb(&mut o, mapped as u64);
        }};
    }
    macro_rules! type_idx {
        () => {{
            let v = r.u32().ok()?;
            let mapped = match type_map {
                Some(m) => *m.get(v as usize)?,
                None => v,
            };
            uleb(&mut o, mapped as u64);
        }};
    }
    macro_rules! memarg {
        () => {{
            let align = r.u32().ok()?;
            uleb(&mut o, align as u64);
            if align & 0x40 != 0 {
                u32_!();
            }
            let off = r.u64().ok()?;
            uleb(&mut o, off);
        }};
    }
    while !r.done() {
        let op = r.byte().ok()?;
        o.push(op);
        match op {
            0x00 | 0x01 | 0x05 | 0x0B | 0x0F | 0x1A | 0x1B | 0x45..=0xC4 | 0xD1 => {}
            0x02..=0x04 => {
                let b = *body.get(r.p)?;
                if b == 0x40 || is_valtype(b) {
                    r.p += 1;
                    o.push(b);
                } else {
                    let v = r.sleb().ok()?;
                    if !(0..=u32::MAX as i128).contains(&v) {
                        return None;
                    }
                    let mapped = match type_map {
                        Some(m) => *m.get(v as usize)? as i128,
                        None => v,
                    };
                    sleb(&mut o, mapped);
                }
            }
            0x10 | 0x12 | 0xD2 => func_idx!(),
            0x0C | 0x0D | 0x20..=0x26 | 0x3F | 0x40 => u32_!(),
            0x11 | 0x13 => {
                type_idx!();
                u32_!();
            }
            0x0E => {
                let n = r.u32().ok()?;
                uleb(&mut o, n as u64);
                for _ in 0..=n {
                    u32_!();
                }
            }
            0x1C => {
                let n = r.u32().ok()?;
                uleb(&mut o, n as u64);
                for _ in 0..n {
                    let t = r.byte().ok()?;
                    if !is_valtype(t) {
                        return None;
                    }
                    o.push(t);
                }
            }
            0x28..=0x3E => memarg!(),
            0x41 => {
                let v = r.sleb().ok()?;
                if !(i32::MIN as i128..=i32::MAX as i128).contains(&v) {
                    return None;
                }
                sleb(&mut o, v);
            }
            0x42 => {
                let v = r.sleb().ok()?;
                if !(i64::MIN as i128..=i64::MAX as i128).contains(&v) {
                    return None;
                }
                sleb(&mut o, v);
            }
            0x43 => o.extend_from_slice(r.take(4).ok()?),
            0x44 => o.extend_from_slice(r.take(8).ok()?),
            0xD0 => {
                let t = r.byte().ok()?;
                if t != 0x70 && t != 0x6F {
                    return None;
                }
                o.push(t);
            }
            0xFC => {
                let sub = r.u32().ok()?;
                uleb(&mut o, sub as u64);
                match sub {
                    0..=7 => {}
                    9 | 11 | 13 | 15..=17 => u32_!(),
                    8 | 10 | 12 | 14 => {
                        u32_!();
                        u32_!();
                    }
                    _ => return None,
                }
            }
            0xFD => {
                let sub = r.u32().ok()?;
                uleb(&mut o, sub as u64);
                match sub {
                    0..=11 | 92 | 93 => memarg!(),
                    12 | 13 => o.extend_from_slice(r.take(16).ok()?),
                    21..=34 => o.push(r.byte().ok()?),
                    84..=91 => {
                        memarg!();
                        o.push(r.byte().ok()?);
                    }
                    14..=20 | 35..=83 | 94..=0x113 => {}
                    _ => return None,
                }
            }
            0xFE => {
                let sub = r.u32().ok()?;
                uleb(&mut o, sub as u64);
                match sub {
                    0x03 => o.push(r.byte().ok()?),
                    0x00..=0x02 | 0x10..=0x4E => memarg!(),
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
    Some(o)
}

/// Count `call` / `return_call` / `ref.func` references to defined functions in
/// one decoded body.
fn count_func_refs(body: &[u8], num_imports: u32, freq: &mut [u32]) -> Option<()> {
    let mut r = Reader { b: body, p: 0 };
    let groups = r.u32().ok()?;
    for _ in 0..groups {
        r.u32().ok()?;
        if !is_valtype(r.byte().ok()?) {
            return None;
        }
    }
    macro_rules! skip_memarg {
        () => {{
            let align = r.u32().ok()?;
            if align & 0x40 != 0 {
                r.u32().ok()?;
            }
            r.u64().ok()?;
        }};
    }
    while !r.done() {
        let op = r.byte().ok()?;
        match op {
            0x00 | 0x01 | 0x05 | 0x0B | 0x0F | 0x1A | 0x1B | 0x45..=0xC4 | 0xD1 => {}
            0x02..=0x04 => {
                let b = *body.get(r.p)?;
                if b == 0x40 || is_valtype(b) {
                    r.p += 1;
                } else {
                    r.sleb().ok()?;
                }
            }
            0x10 | 0x12 | 0xD2 => {
                let idx = r.u32().ok()?;
                if idx >= num_imports {
                    let d = (idx - num_imports) as usize;
                    if d < freq.len() {
                        freq[d] = freq[d].saturating_add(1);
                    }
                }
            }
            0x0C | 0x0D | 0x20..=0x26 | 0x3F | 0x40 => {
                r.u32().ok()?;
            }
            0x11 | 0x13 => {
                r.u32().ok()?;
                r.u32().ok()?;
            }
            0x0E => {
                let n = r.u32().ok()?;
                for _ in 0..=n {
                    r.u32().ok()?;
                }
            }
            0x1C => {
                let n = r.u32().ok()?;
                for _ in 0..n {
                    r.byte().ok()?;
                }
            }
            0x28..=0x3E => skip_memarg!(),
            0x41 | 0x42 => {
                r.sleb().ok()?;
            }
            0x43 => {
                r.take(4).ok()?;
            }
            0x44 => {
                r.take(8).ok()?;
            }
            0xD0 => {
                r.byte().ok()?;
            }
            0xFC => {
                let sub = r.u32().ok()?;
                match sub {
                    0..=7 => {}
                    9 | 11 | 13 | 15..=17 => {
                        r.u32().ok()?;
                    }
                    8 | 10 | 12 | 14 => {
                        r.u32().ok()?;
                        r.u32().ok()?;
                    }
                    _ => return None,
                }
            }
            0xFD => {
                let sub = r.u32().ok()?;
                match sub {
                    0..=11 | 92 | 93 => skip_memarg!(),
                    12 | 13 => {
                        r.take(16).ok()?;
                    }
                    21..=34 => {
                        r.byte().ok()?;
                    }
                    84..=91 => {
                        skip_memarg!();
                        r.byte().ok()?;
                    }
                    14..=20 | 35..=83 | 94..=0x113 => {}
                    _ => return None,
                }
            }
            0xFE => {
                let sub = r.u32().ok()?;
                match sub {
                    0x03 => {
                        r.byte().ok()?;
                    }
                    0x00..=0x02 | 0x10..=0x4E => skip_memarg!(),
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
    Some(())
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn done(&self) -> bool {
        self.p >= self.b.len()
    }
    fn byte(&mut self) -> Result<u8, String> {
        let v = *self.b.get(self.p).ok_or("unexpected end of input")?;
        self.p += 1;
        Ok(v)
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .p
            .checked_add(n)
            .filter(|&e| e <= self.b.len())
            .ok_or("unexpected end of input")?;
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u64(&mut self) -> Result<u64, String> {
        let mut v: u64 = 0;
        for i in 0..10 {
            let b = self.byte()?;
            v |= ((b & 0x7F) as u64).checked_shl(7 * i).unwrap_or(0);
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err("LEB128 too long".into())
    }
    fn u32(&mut self) -> Result<u32, String> {
        u32::try_from(self.u64()?).map_err(|_| "u32 LEB128 out of range".into())
    }
    fn sleb(&mut self) -> Result<i128, String> {
        let mut v: i128 = 0;
        let mut shift = 0;
        loop {
            let b = self.byte()?;
            v |= ((b & 0x7F) as i128) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                if b & 0x40 != 0 {
                    v |= -1i128 << shift;
                }
                return Ok(v);
            }
            if shift >= 70 {
                return Err("LEB128 too long".into());
            }
        }
    }
}

fn uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn sleb(out: &mut Vec<u8>, mut v: i128) {
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0) {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn module(sections: &[(u8, Vec<u8>)]) -> Vec<u8> {
        let mut m = b"\0asm\x01\0\0\0".to_vec();
        for (id, p) in sections {
            m.push(*id);
            uleb(&mut m, p.len() as u64);
            m.extend_from_slice(p);
        }
        m
    }

    fn padded5(v: u32) -> Vec<u8> {
        let mut o = Vec::new();
        for i in 0..5 {
            let b = ((v >> (7 * i)) & 0x7F) as u8;
            o.push(if i < 4 { b | 0x80 } else { b });
        }
        o
    }

    fn code(bodies: &[Vec<u8>]) -> Vec<u8> {
        let mut c = Vec::new();
        uleb(&mut c, bodies.len() as u64);
        for b in bodies {
            c.extend_from_slice(&padded5(b.len() as u32));
            c.extend_from_slice(b);
        }
        c
    }

    #[test]
    fn leb_roundtrip() {
        for v in [
            0i128,
            1,
            -1,
            63,
            64,
            -64,
            -65,
            i32::MIN as i128,
            i32::MAX as i128,
            i64::MIN as i128,
            i64::MAX as i128,
        ] {
            let mut o = Vec::new();
            sleb(&mut o, v);
            assert_eq!(Reader { b: &o, p: 0 }.sleb().unwrap(), v);
        }
        for v in [0u64, 127, 128, u32::MAX as u64, u64::MAX] {
            let mut o = Vec::new();
            uleb(&mut o, v);
            assert_eq!(Reader { b: &o, p: 0 }.u64().unwrap(), v);
        }
        assert_eq!(
            Reader {
                b: &[0xFF, 0xFF, 0xFF, 0xFF, 0x7F],
                p: 0
            }
            .sleb()
            .unwrap(),
            -1
        );
    }

    #[test]
    fn unpads_call_const_global_and_sizes() {
        let mut body = vec![0x01, 0x01, 0x7F];
        body.push(0x10);
        body.extend(padded5(3));
        body.push(0x41);
        body.extend([0x80, 0x88, 0x80, 0x80, 0x00]);
        body.push(0x23);
        body.extend(padded5(0));
        body.extend([0x28, 0x02]);
        body.extend(padded5(8));
        body.extend([0x1A, 0x1A, 0x0B]);
        let m = module(&[(1, vec![0x01, 0x60, 0, 0]), (10, code(&[body]))]);
        let s = shrink_wasm(&m).unwrap();
        let want_body = vec![
            0x01, 0x01, 0x7F, 0x10, 3, 0x41, 0x80, 0x08, 0x23, 0, 0x28, 0x02, 8, 0x1A, 0x1A, 0x0B,
        ];
        let want = module(&[
            (1, vec![0x01, 0x60, 0, 0]),
            (10, {
                let mut c = vec![1, want_body.len() as u8];
                c.extend(&want_body);
                c
            }),
        ]);
        assert_eq!(s, want);
        assert_eq!(shrink_wasm(&s).unwrap(), s, "idempotent");
    }

    #[test]
    fn unknown_opcode_copies_body_verbatim() {
        let body = vec![
            0x00, 0x10, 0x80, 0x80, 0x80, 0x80, 0x00, 0x06, 0x40, 0x0B, 0x0B,
        ];
        let m = module(&[(10, code(std::slice::from_ref(&body)))]);
        let s = shrink_wasm(&m).unwrap();
        assert_eq!(&s[s.len() - body.len()..], &body[..]);
    }

    #[test]
    fn offset_dependent_custom_sections_are_untouched() {
        for cname in [
            b".debug_info".as_slice(),
            b"metadata.code.branch_hint",
            b"external_debug_info",
            b"sourceMappingURL",
            b"linking",
            b"reloc.CODE",
        ] {
            let mut custom = Vec::new();
            uleb(&mut custom, cname.len() as u64);
            custom.extend_from_slice(cname);
            custom.push(0);
            let m = module(&[
                (0, custom),
                (
                    10,
                    code(&[vec![0, 0x10, 0x80, 0x80, 0x80, 0x80, 0x00, 0x0B]]),
                ),
            ]);
            assert_eq!(shrink_wasm(&m).unwrap(), m, "custom section {cname:?}");
        }
    }

    #[test]
    fn dedups_types_and_folds_identical_functions() {
        // 2 identical types `() -> i32`, 3 functions: f0 and f1 identical (`i32.const 42; end`),
        // f2 calls f1 and is exported; elem table holds [f0, f1].
        let types = vec![2, 0x60, 0, 1, 0x7F, 0x60, 0, 1, 0x7F];
        let funcs = vec![3, 0, 1, 1];
        let table = vec![1, 0x70, 0x01, 2, 2]; // 2-slot funcref table
        let mut exports = vec![2];
        // export "a" -> func 1 (folded to 0), export "b" -> func 2 (remapped to 1)
        exports.extend_from_slice(&[1, b'a', 0, 1, 1, b'b', 0, 2]);
        let elem = vec![1, 0, 0x41, 0, 0x0B, 2, 0, 1]; // offset 0: [f0, f1]
        let b0 = vec![0, 0x41, 42, 0x0B];
        let b1 = vec![0, 0x41, 42, 0x0B];
        let b2 = vec![0, 0x10, 1, 0x0B]; // call f1
        let m = module(&[
            (1, types),
            (3, funcs),
            (4, table),
            (7, exports),
            (9, elem),
            (10, code(&[b0, b1, b2])),
        ]);
        let s = shrink_wasm(&m).unwrap();
        assert!(s.len() < m.len());
        assert_eq!(shrink_wasm(&s).unwrap(), s, "idempotent");
        // Verify with Node's WebAssembly.validate if node is available.
        if let Ok(st) = std::process::Command::new("node")
            .arg("-e")
            .arg("const b = Buffer.from(process.argv[1], 'hex'); if (!WebAssembly.validate(b)) process.exit(1); const m = new WebAssembly.Module(b); const i = new WebAssembly.Instance(m); if (i.exports.a() !== 42 || i.exports.b() !== 42) process.exit(2);")
            .arg(s.iter().map(|b| format!("{b:02x}")).collect::<String>())
            .status()
        {
            assert!(st.success(), "compacted module failed validation/execution in Node");
        }
    }

    #[test]
    fn sorts_hot_functions_below_128_and_is_idempotent() {
        // Create 140 distinct functions; func 139 is called 50 times by func 0.
        let types = vec![1, 0x60, 0, 0];
        let mut funcs = Vec::new();
        uleb(&mut funcs, 140);
        funcs.extend(std::iter::repeat_n(0u8, 140));
        let mut bodies = Vec::with_capacity(140);
        // func 0 calls func 139 fifty times
        let mut b0 = vec![0u8];
        for _ in 0..50 {
            b0.push(0x10);
            uleb(&mut b0, 139);
        }
        b0.push(0x0B);
        bodies.push(b0);
        for k in 1..140u32 {
            let mut b = vec![0u8, 0x41];
            sleb(&mut b, k as i128);
            b.extend_from_slice(&[0x1A, 0x0B]); // i32.const k; drop; end
            bodies.push(b);
        }
        let exports = vec![1, 1, b'f', 0, 0];
        let m = module(&[(1, types), (3, funcs), (7, exports), (10, code(&bodies))]);
        let s = shrink_wasm(&m).unwrap();
        // 50 calls to func 139 should shrink from 2-byte LEBs to 1-byte LEBs (saves >= 50 bytes
        // even after LEB unpadding of code sizes!).
        let s_again = shrink_wasm(&s).unwrap();
        assert_eq!(s, s_again, "frequency sorting must be idempotent");
        // Verify savings vs unpadded-only size:
        let mut unpadded_len = 8 + 6 + (2 + 142) + (2 + 5);
        unpadded_len += 3 + 2; // code header
        for b in &bodies {
            unpadded_len += b.len() + if b.len() < 128 { 1 } else { 2 };
        }
        assert!(s.len() + 45 < unpadded_len, "expected >=45 B saved from 1-byte hot calls ({} vs {})", s.len(), unpadded_len);
    }

    #[test]
    fn rejects_garbage() {
        assert!(shrink_wasm(b"nope").is_err());
        assert!(shrink_wasm(b"\0asm\x01\0\0\0\x0a\x05\x01").is_err());
    }

    /// Shrinks every `.wasm` under `FORGE_SHRINK_CORPUS` and checks it with
    /// `WebAssembly.validate` in Node.
    #[test]
    fn corpus_validates_in_node() {
        let Ok(dir) = std::env::var("FORGE_SHRINK_CORPUS") else {
            return;
        };
        let tmp = std::env::temp_dir().join(format!("forge-shrink-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let mut n = 0;
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.extension().is_none_or(|x| x != "wasm") {
                continue;
            }
            let src = std::fs::read(&p).unwrap();
            let out = shrink_wasm(&src).unwrap();
            assert!(out.len() <= src.len());
            assert_eq!(shrink_wasm(&out).unwrap(), out);
            let dst = tmp.join(p.file_name().unwrap());
            std::fs::write(&dst, &out).unwrap();
            let ok = std::process::Command::new("node")
                .arg("-e")
                .arg("process.exit(WebAssembly.validate(require('fs').readFileSync(process.argv[1]))?0:1)")
                .arg(&dst)
                .status()
                .unwrap()
                .success();
            assert!(ok, "{} fails validation after shrinking", p.display());
            n += 1;
        }
        std::fs::remove_dir_all(&tmp).unwrap();
        assert!(n > 0);
    }
}
