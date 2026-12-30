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
//!   sections (such as `name`) are present so symbol/name tables stay valid;
//!   per-body peepholes still run unless a `name` section carries local or
//!   label names, whose indices they would change;
//! * type deduplication is skipped when a `name` section has a type-indexed
//!   subsection (type, field, or parameter names), which it does not rewrite;
//! * type dedup, ICF and renumbering are skipped when the module has a
//!   section they do not rewrite (a Tag section, a table with an
//!   initializer expression or a typed reference type, ...), and each one
//!   commits all of its sections at once or none;
//! * [`check_shrunk`] compares the result with its input structurally, for
//!   callers to keep the input when it disagrees.

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

type TrimRejectKey = (u32, u32, SmallVec<[(u32, u32); 4]>);
type InlineBatchRejectKey = (u32, u32, SmallVec<[(u32, u32); 4]>);

/// Per-module memoization state shared across `shrink_wasm`'s outer fixed-point
/// loop and `fold_and_sort_funcs_in`'s inner rounds so already-converged bodies
/// and previously rejected trim/inline candidates are not re-optimized until a
/// participating function actually changes.
#[derive(Clone)]
struct ShrinkMemo {
    func_ids: Vec<u32>,
    func_vers: Vec<u32>,
    body_opt_done: Vec<bool>,
    rejected_trim: FxHashSet<TrimRejectKey>,
    rejected_inline: FxHashSet<(u32, u32, u32, u32)>,
    rejected_inline_batch: FxHashSet<InlineBatchRejectKey>,
}

impl ShrinkMemo {
    fn new(n: usize) -> Self {
        Self {
            func_ids: (0..n as u32).collect(),
            func_vers: vec![0; n],
            body_opt_done: vec![false; n],
            rejected_trim: FxHashSet::default(),
            rejected_inline: FxHashSet::default(),
            rejected_inline_batch: FxHashSet::default(),
        }
    }

    fn remap(&mut self, keep_order: &[usize]) {
        self.func_ids = keep_order.iter().map(|&old_d| self.func_ids[old_d]).collect();
        self.func_vers = keep_order.iter().map(|&old_d| self.func_vers[old_d]).collect();
        self.body_opt_done = keep_order.iter().map(|&old_d| self.body_opt_done[old_d]).collect();
    }

    fn bump(&mut self, d: usize, opt_done: bool) {
        self.func_vers[d] = self.func_vers[d].wrapping_add(1);
        self.body_opt_done[d] = opt_done;
    }
}

/// Check the framing of a cached object from [`crate::object::write`].
/// Its linking section identifies a relocatable object. The writer always
/// ends with target_features, so even truncation at a section boundary
/// misses the cache. The caller separately verifies the content digest.
pub fn complete_object(bytes: &[u8]) -> bool {
    fn check(mut r: Reader<'_>) -> Result<bool, String> {
        let mut linking = false;
        while !r.done() {
            let id = r.byte()?;
            let size = r.u32()? as usize;
            let payload = r.take(size)?;
            if id == 0 {
                let mut c = Reader { b: payload, p: 0 };
                let len = c.u32()? as usize;
                match c.take(len)? {
                    b"linking" => linking = c.u32()? == crate::object::LINKING_VERSION,
                    b"target_features" => return Ok(linking && r.done() && !c.done()),
                    _ => {}
                }
            }
        }
        Ok(false)
    }
    bytes.starts_with(b"\0asm\x01\0\0\0") && check(Reader { b: bytes, p: 8 }).unwrap_or(false)
}

/// Compact a linked WebAssembly module. Returns the input unchanged when the
/// module carries offset-dependent custom sections.
pub fn shrink_wasm(bytes: &[u8]) -> Result<Vec<u8>, String> {
    if bytes.len() < 8 || &bytes[..4] != b"\0asm" || bytes[4..8] != [1, 0, 0, 0] {
        return Err("not a WebAssembly 1.0 module".into());
    }
    let mut sections: Vec<(u8, Vec<u8>)> = Vec::new();
    let mut allow_func_remap = true;
    let mut allow_type_dedup = true;
    let mut allow_body_opt = true;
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
            if name == b"name" {
                let (types, bodies) =
                    name_section_index_kinds(Reader { b: payload, p: c.p }).unwrap_or((true, true));
                allow_type_dedup &= !types;
                allow_body_opt &= !bodies;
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

    // Pass 2: deduplicate identical Type entries if every code body decoded
    // and no name subsection refers to the old type indices.
    if all_bodies_decoded && allow_type_dedup {
        let _ = dedup_types(&mut sections, &mut bodies);
    }

    // Pass 2.5, 3, and 4: per-body peepholes + whole-module ICF/trampolines/
    // dead-param trimming/single-caller inlining + frequency sorting, iterated
    // to a fixed point so Pass 4 LEB shifts never break idempotency. When
    // index-bearing custom sections block whole-module remapping, per-body
    // peepholes still run unless local or label names would go stale.
    if all_bodies_decoded
        && let Some(ref mut func_bodies) = bodies
    {
        let mut memo = ShrinkMemo::new(func_bodies.len());
        if allow_func_remap {
            for _ in 0..3 {
                let _ = optimize_code_bodies(&sections, func_bodies, &mut memo);
                if !fold_and_sort_funcs(&mut sections, func_bodies, &mut memo).unwrap_or(false) {
                    break;
                }
            }
        } else if allow_body_opt {
            let _ = optimize_code_bodies(&sections, func_bodies, &mut memo);
        }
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

/// Whether the subsections following a `name` custom section's name string
/// include a map keyed by type indices (type names 4, field names 10, or
/// parameter names 12) and one keyed by body indices (local names 2, label
/// names 3). `None` when the subsection sequence is malformed.
fn name_section_index_kinds(mut r: Reader<'_>) -> Option<(bool, bool)> {
    let mut types = false;
    let mut bodies = false;
    while !r.done() {
        let id = r.byte().ok()?;
        let size = r.u32().ok()? as usize;
        r.take(size).ok()?;
        types |= matches!(id, 4 | 10 | 12);
        bodies |= matches!(id, 2 | 3);
    }
    Some((types, bodies))
}

// ------------------------------------------------------------------ sanity check

/// What [`check_shrunk`] compares between a module and its shrunk copy.
struct Outline {
    /// Section ids in order, with the name of each custom section.
    order: Vec<(u8, Vec<u8>)>,
    /// Sections the shrinker never rewrites (Memory, Global, Data,
    /// DataCount, Table, custom), by position in `order`.
    fixed: Vec<Vec<u8>>,
    /// Number of types: `Some(0)` without a Type section, `None` when the
    /// Type section holds a form [`parse_type_section`] does not read.
    types: Option<usize>,
    /// (module, name, kind) of every import.
    imports: Vec<(Vec<u8>, Vec<u8>, u8)>,
    imported_funcs: u32,
    /// Type index of every defined function.
    funcs: Vec<u32>,
    /// (name, kind) of every export, and the function index of the
    /// function exports.
    exports: Vec<(Vec<u8>, u8)>,
    export_funcs: Vec<u32>,
    start: Option<u32>,
    /// Length of each element segment, and every function it holds.
    elem_lens: Vec<usize>,
    elem_funcs: Vec<u32>,
    bodies: Vec<Vec<u8>>,
}

fn outline(bytes: &[u8]) -> Result<Outline, String> {
    if bytes.len() < 8 || &bytes[..4] != b"\0asm" || bytes[4..8] != [1, 0, 0, 0] {
        return Err("not a WebAssembly 1.0 module".into());
    }
    // Section order of the spec (DataCount before Code, Tag after Memory).
    let rank = |id: u8| -> Option<u8> {
        Some(match id {
            1..=5 => id,
            13 => 6,
            6..=9 => id + 1,
            12 => 11,
            10 => 12,
            11 => 13,
            _ => return None,
        })
    };
    let mut o = Outline {
        order: Vec::new(),
        fixed: Vec::new(),
        types: None,
        imports: Vec::new(),
        imported_funcs: 0,
        funcs: Vec::new(),
        exports: Vec::new(),
        export_funcs: Vec::new(),
        start: None,
        elem_lens: Vec::new(),
        elem_funcs: Vec::new(),
        bodies: Vec::new(),
    };
    let mut last_rank = 0u8;
    let mut has_func_section = false;
    let mut r = Reader { b: bytes, p: 8 };
    while !r.done() {
        let id = r.byte()?;
        let size = r.u32()? as usize;
        let payload = r.take(size)?;
        if id == 0 {
            let mut c = Reader { b: payload, p: 0 };
            let len = c.u32()? as usize;
            o.order.push((0, c.take(len)?.to_vec()));
            o.fixed.push(payload.to_vec());
            continue;
        }
        let rk = rank(id).ok_or_else(|| format!("unknown section {id}"))?;
        if rk <= last_rank {
            return Err(format!("section {id} out of order"));
        }
        last_rank = rk;
        o.order.push((id, Vec::new()));
        let bad = |what: &str| format!("malformed {what} section");
        match id {
            1 => o.types = parse_type_section(payload).map(|t| t.len()),
            2 => {
                let mut c = Reader { b: payload, p: 0 };
                for _ in 0..c.u32()? {
                    let ml = c.u32()? as usize;
                    let module = c.take(ml)?.to_vec();
                    let nl = c.u32()? as usize;
                    let name = c.take(nl)?.to_vec();
                    let kind = c.byte()?;
                    match kind {
                        0x00 => {
                            c.u32()?;
                            o.imported_funcs += 1;
                        }
                        0x01 => {
                            c.byte()?;
                            skip_limits(&mut c).ok_or_else(|| bad("import"))?;
                        }
                        0x02 => skip_limits(&mut c).ok_or_else(|| bad("import"))?,
                        0x03 => {
                            // A plain value type and a mutability flag;
                            // typed references are longer and not read.
                            let (ty, mutable) = (c.byte()?, c.byte()?);
                            if !is_valtype(ty) || mutable > 1 {
                                return Err(bad("import"));
                            }
                        }
                        _ => return Err(bad("import")),
                    }
                    o.imports.push((module, name, kind));
                }
                if !c.done() {
                    return Err(bad("import"));
                }
            }
            3 => {
                o.funcs = parse_function_section(payload).ok_or_else(|| bad("function"))?;
                has_func_section = true;
            }
            7 => {
                for e in parse_exports(payload).ok_or_else(|| bad("export"))? {
                    if e.kind == 0 {
                        o.export_funcs.push(e.index);
                    }
                    o.exports.push((e.name, e.kind));
                }
            }
            8 => {
                let mut c = Reader { b: payload, p: 0 };
                o.start = Some(c.u32()?);
                if !c.done() {
                    return Err(bad("start"));
                }
            }
            9 => {
                // Forms the shrinker does not read are left as they were
                // (`fixed` compares them).
                match parse_elems(payload) {
                    Some(segs) => {
                        for seg in segs {
                            o.elem_lens.push(seg.funcs.len());
                            o.elem_funcs.extend(seg.funcs);
                        }
                    }
                    None => o.fixed.push(payload.to_vec()),
                }
            }
            10 => {
                let mut c = Reader { b: payload, p: 0 };
                for _ in 0..c.u32()? {
                    let n = c.u32()? as usize;
                    o.bodies.push(c.take(n)?.to_vec());
                }
                if !c.done() {
                    return Err(bad("code"));
                }
            }
            _ => o.fixed.push(payload.to_vec()),
        }
    }
    if !o.order.iter().any(|&(id, _)| id == 1) {
        o.types = Some(0);
    }
    if o.funcs.len() != o.bodies.len() && (has_func_section || !o.bodies.is_empty()) {
        return Err(format!("{} functions but {} bodies", o.funcs.len(), o.bodies.len()));
    }
    Ok(o)
}

/// A structural check of `after`, the result of [`shrink_wasm`] on
/// `before`, for callers to keep `before` when it fails: both parse; the
/// sections come in the spec's order; the imports, exports (by name and
/// kind), section sequence and every section the shrinker does not rewrite
/// (Memory, Global, Data, Table, custom ones) are unchanged; there are no
/// more functions than before; every type, function, export, start and
/// element index is in range; and every body that decoded before decodes
/// after.
pub fn check_shrunk(before: &[u8], after: &[u8]) -> Result<(), String> {
    let a = outline(before)?;
    let b = outline(after)?;
    if a.order != b.order {
        return Err("the section sequence changed".into());
    }
    if a.fixed != b.fixed {
        return Err("a section the shrinker keeps changed".into());
    }
    if a.imports != b.imports || a.imported_funcs != b.imported_funcs {
        return Err("the imports changed".into());
    }
    if a.exports != b.exports {
        return Err("the exports changed".into());
    }
    if a.elem_lens != b.elem_lens || a.start.is_some() != b.start.is_some() {
        return Err("the element segments or the start function changed".into());
    }
    // A Type section that read before reads after: a failed parse of
    // `after` must not skip the index checks below.
    if a.types.is_some() != b.types.is_some() {
        return Err("the Type section no longer parses".into());
    }
    if b.funcs.len() > a.funcs.len() || b.types > a.types {
        return Err("the module gained functions or types".into());
    }
    let nfuncs = b.imported_funcs as usize + b.funcs.len();
    let func_ok = |f: &u32| (*f as usize) < nfuncs;
    if !b.export_funcs.iter().all(func_ok) || !b.elem_funcs.iter().all(func_ok) || !b.start.iter().all(func_ok) {
        return Err("a function index is out of range".into());
    }
    if let Some(nt) = b.types {
        if b.funcs.iter().any(|&t| t as usize >= nt) {
            return Err("a type index is out of range".into());
        }
        let types: Vec<u32> = (0..nt as u32).collect();
        let funcs: Vec<u32> = (0..nfuncs as u32).collect();
        let decoded_before = a.bodies.iter().all(|x| rewrite_body(x, None, None).is_some());
        for (k, body) in b.bodies.iter().enumerate() {
            if decoded_before && rewrite_body(body, Some(&types), Some(&funcs)).is_none() {
                return Err(format!("body {k} does not decode or names an index out of range"));
            }
        }
    }
    Ok(())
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

/// Whether every section is one the structural passes ([`dedup_types`],
/// [`fold_and_sort_funcs`]) fully account for: the MVP sections and
/// DataCount, tables of plain `funcref`/`externref` without an
/// initializer expression, and an Element section [`parse_elems`] reads.
/// A Tag section (13), typed references or anything newer may hold type
/// or function indices they would not remap.
fn sections_understood(sections: &[(u8, Vec<u8>)]) -> bool {
    sections.iter().all(|(id, p)| match id {
        0 | 1 | 2 | 3 | 5 | 6 | 7 | 8 | 10 | 11 | 12 => true,
        4 => plain_tables(p).is_some(),
        9 => parse_elems(p).is_some(),
        _ => false,
    })
}

/// A Table section of `funcref`/`externref` tables with limits only (no
/// `0x40 0x00` initializer-expression form).
fn plain_tables(payload: &[u8]) -> Option<()> {
    let mut r = Reader { b: payload, p: 0 };
    let count = r.u32().ok()?;
    for _ in 0..count {
        if !matches!(r.byte().ok()?, 0x70 | 0x6F) {
            return None;
        }
        skip_limits(&mut r)?;
    }
    r.done().then_some(())
}

fn dedup_types(sections: &mut [(u8, Vec<u8>)], bodies: &mut Option<Vec<Vec<u8>>>) -> Option<()> {
    if !sections_understood(sections) {
        return None;
    }
    // Globals of a typed reference type would name a type index.
    if let Some((_, p)) = sections.iter().find(|(id, _)| *id == 6) {
        check_globals_no_funcref(p)?;
    }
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
        Some(bodies) => {
            let mut nb = Vec::with_capacity(bodies.len());
            for b in bodies {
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
                if !matches!(r.byte().ok()?, 0x70 | 0x6F) {
                    return None;
                }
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

fn parse_imported_func_types(payload: &[u8]) -> Option<Vec<u32>> {
    let mut r = Reader { b: payload, p: 0 };
    let count = r.u32().ok()?;
    let mut out = Vec::new();
    for _ in 0..count {
        let mlen = r.u32().ok()? as usize;
        r.take(mlen).ok()?;
        let nlen = r.u32().ok()? as usize;
        r.take(nlen).ok()?;
        match r.byte().ok()? {
            0x00 => out.push(r.u32().ok()?),
            0x01 => {
                if !matches!(r.byte().ok()?, 0x70 | 0x6F) {
                    return None;
                }
                skip_limits(&mut r)?;
            }
            0x02 => skip_limits(&mut r)?,
            0x03 => {
                r.take(2).ok()?;
            }
            _ => return None,
        }
    }
    r.done().then_some(out)
}

type TypeSig = (Vec<crate::encode::ValType>, Vec<crate::encode::ValType>);

fn parse_type_sigs(payload: &[u8]) -> Option<Vec<TypeSig>> {
    let mut r = Reader { b: payload, p: 0 };
    let count = r.u32().ok()? as usize;
    let mut out = Vec::with_capacity(count);
    let parse_vt = |b: u8| match b {
        0x7F => Some(crate::encode::ValType::I32),
        0x7E => Some(crate::encode::ValType::I64),
        0x7D => Some(crate::encode::ValType::F32),
        0x7C => Some(crate::encode::ValType::F64),
        0x7B => Some(crate::encode::ValType::V128),
        _ => None,
    };
    for _ in 0..count {
        if r.byte().ok()? != 0x60 {
            return None;
        }
        let nparams = r.u32().ok()? as usize;
        let mut params = Vec::with_capacity(nparams);
        for _ in 0..nparams {
            params.push(parse_vt(r.byte().ok()?)?);
        }
        let nresults = r.u32().ok()? as usize;
        let mut results = Vec::with_capacity(nresults);
        for _ in 0..nresults {
            results.push(parse_vt(r.byte().ok()?)?);
        }
        out.push((params, results));
    }
    r.done().then_some(out)
}

fn optimize_code_bodies(sections: &[(u8, Vec<u8>)], bodies: &mut [Vec<u8>], memo: &mut ShrinkMemo) -> Option<()> {
    let type_payload = &sections.iter().find(|(id, _)| *id == 1)?.1;
    let func_payload = &sections.iter().find(|(id, _)| *id == 3)?.1;
    let type_sigs = parse_type_sigs(type_payload)?;
    let def_types = parse_function_section(func_payload)?;
    if def_types.len() != bodies.len() {
        return None;
    }
    let imp_types = match sections.iter().find(|(id, _)| *id == 2) {
        Some((_, p)) => parse_imported_func_types(p)?,
        None => Vec::new(),
    };
    let type_arities: Vec<crate::peephole::FuncArity> = type_sigs
        .iter()
        .map(|(p, r)| crate::peephole::FuncArity { params: p.len(), results: r.len() })
        .collect();
    let mut func_arities = Vec::with_capacity(imp_types.len() + def_types.len());
    for &t in imp_types.iter().chain(def_types.iter()) {
        func_arities.push(*type_arities.get(t as usize)?);
    }
    let mut dirty: Vec<usize> = Vec::new();
    let mut dirty_bytes = 0usize;
    for (d, body) in bodies.iter().enumerate() {
        if !memo.body_opt_done[d] {
            if (def_types[d] as usize) >= type_sigs.len() {
                return None;
            }
            dirty.push(d);
            dirty_bytes += body.len();
        }
    }
    if dirty.is_empty() {
        return Some(());
    }
    let nthreads = forge_ir::threads::limit().min(dirty.len());
    if nthreads <= 1 || dirty.len() < 4 || dirty_bytes < 16_384 {
        for d in dirty {
            let (ref params, ref results) = type_sigs[def_types[d] as usize];
            if let Some(new_body) =
                crate::peephole::optimize_body(&bodies[d], params, results, &type_arities, &func_arities)
            {
                bodies[d] = new_body;
                memo.bump(d, true);
            } else {
                memo.body_opt_done[d] = true;
            }
        }
        return Some(());
    }
    // Sort largest bodies first so worker threads finish balanced without tail lag.
    dirty.sort_unstable_by_key(|&d| (std::cmp::Reverse(bodies[d].len()), d));
    let results: Vec<std::sync::Mutex<Option<Vec<u8>>>> = (0..dirty.len()).map(|_| std::sync::Mutex::new(None)).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let bodies_ref: &[Vec<u8>] = bodies;
    forge_ir::threads::run(nthreads, || {
        loop {
            let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if idx >= dirty.len() {
                break;
            }
            let d = dirty[idx];
            let (ref params, ref results_ty) = type_sigs[def_types[d] as usize];
            if let Some(new_body) = crate::peephole::optimize_body(
                &bodies_ref[d],
                params,
                results_ty,
                &type_arities,
                &func_arities,
            ) {
                *results[idx].lock().unwrap() = Some(new_body);
            }
        }
    });
    for (slot, d) in results.into_iter().zip(dirty) {
        if let Some(new_body) = slot.into_inner().unwrap() {
            bodies[d] = new_body;
            memo.bump(d, true);
        } else {
            memo.body_opt_done[d] = true;
        }
    }
    Some(())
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
                if !matches!(r.byte().ok()?, 0x70 | 0x6F) {
                    return None;
                }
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

/// Whole-module ICF, dead-param trimming, single-caller inlining, and frequency
/// sort. Atomic: it works on copies of `bodies` and of the sections it rewrites,
/// and commits them together only once every step succeeded, so a module it
/// cannot fully rewrite is left exactly as it came. Returns `Some(true)` when
/// anything changed.
fn fold_and_sort_funcs(
    sections: &mut [(u8, Vec<u8>)],
    bodies: &mut Vec<Vec<u8>>,
    memo: &mut ShrinkMemo,
) -> Option<bool> {
    if !sections_understood(sections) {
        return None;
    }
    let mut work = bodies.clone();
    let mut work_memo = memo.clone();
    let commit = fold_and_sort_funcs_in(sections, &mut work, &mut work_memo)?;
    let changed = !commit.is_empty();
    for (pos, payload) in commit {
        sections[pos].1 = payload;
    }
    *bodies = work;
    *memo = work_memo;
    Some(changed)
}

/// [`fold_and_sort_funcs`] on `bodies`, returning the new payloads of the
/// sections by position (empty: nothing changed) without touching them.
fn fold_and_sort_funcs_in(
    sections: &[(u8, Vec<u8>)],
    bodies: &mut Vec<Vec<u8>>,
    memo: &mut ShrinkMemo,
) -> Option<Vec<(usize, Vec<u8>)>> {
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

    // A funcref exposes function identity through ref.eq and to the host.
    // Keep exported and element-referenced functions distinct during ICF.
    // Every ref.func declaration that reaches this pass is covered here:
    // Global, Data, and Table forms carrying ref.func disable the pass above.
    let mut pinned = vec![false; bodies.len()];
    {
        let mut pin = |f: u32| {
            if f >= num_imports {
                let d = (f - num_imports) as usize;
                if d < pinned.len() {
                    pinned[d] = true;
                }
            }
        };
        if let Some(exps) = &exports {
            for e in exps {
                if e.kind == 0x00 {
                    pin(e.index);
                }
            }
        }
        if let Some(segs) = &elems {
            for seg in segs {
                for &f in &seg.funcs {
                    pin(f);
                }
            }
        }
    }

    let mut any_changed = false;

    // Parse type signatures and imported function types so Pass 3 can run:
    // - ICF + exact forwarding trampoline elimination
    // - Trailing unused-parameter trimming (reusing existing type entries only)
    // - Single-caller unpinned function inlining
    let type_sigs: Option<Vec<TypeSig>> = sections
        .iter()
        .find(|(id, _)| *id == 1)
        .and_then(|(_, p)| parse_type_sigs(p));
    let type_arities: Option<Vec<crate::peephole::FuncArity>> = type_sigs.as_ref().map(|sigs| {
        sigs.iter()
            .map(|(p, r)| crate::peephole::FuncArity { params: p.len(), results: r.len() })
            .collect()
    });
    let imp_func_types: Vec<u32> = match sections.iter().find(|(id, _)| *id == 2) {
        Some((_, p)) => parse_imported_func_types(p).unwrap_or_default(),
        None => Vec::new(),
    };

    let build_func_arities = |imp_types: &[u32], def_types: &[u32], t_arities: &[crate::peephole::FuncArity]| -> Option<Vec<crate::peephole::FuncArity>> {
        let mut out = Vec::with_capacity(imp_types.len() + def_types.len());
        for &t in imp_types.iter().chain(def_types.iter()) {
            out.push(*t_arities.get(t as usize)?);
        }
        Some(out)
    };

    let sig_lookup: FxHashMap<(&[crate::encode::ValType], &[crate::encode::ValType]), u32> = type_sigs
        .as_ref()
        .map(|sigs| {
            let mut m = FxHashMap::default();
            for (idx, (p, r)) in sigs.iter().enumerate() {
                m.entry((p.as_slice(), r.as_slice())).or_insert(idx as u32);
            }
            m
        })
        .unwrap_or_default();

    // Pass 3: Whole-module ICF + trampoline elimination + trailing dead-param
    // trimming + single-caller inlining, iterated to a fixed point.
    for _outer_round in 0..16 {
        let mut outer_changed = false;

        // Pass 3a: ICF + exact forwarding trampoline elimination to fixed point.
        loop {
            let nd = bodies.len();
            let total_funcs = num_imports as usize + nd;
            let mut forward_to: Vec<Option<u32>> = vec![None; nd];
            if let Some(ref sigs) = type_sigs
                && imp_func_types.len() == num_imports as usize
            {
                let type_of_func = |f: u32| -> Option<u32> {
                    let fi = f as usize;
                    if fi < imp_func_types.len() {
                        Some(imp_func_types[fi])
                    } else {
                        func_types.get(fi - imp_func_types.len()).copied()
                    }
                };
                for d in 0..nd {
                    if pinned[d] {
                        continue;
                    }
                    let tidx = func_types[d];
                    let Some((params, _)) = sigs.get(tidx as usize) else { continue };
                    let Some(target) = crate::peephole::exact_forwarding_target(&bodies[d], params.len()) else {
                        continue;
                    };
                    let self_idx = num_imports + d as u32;
                    if (target as usize) < total_funcs && target != self_idx && type_of_func(target) == Some(tidx) {
                        forward_to[d] = Some(target);
                    }
                }
                for d in 0..nd {
                    if let Some(mut cur) = forward_to[d] {
                        let self_idx = num_imports + d as u32;
                        let mut steps = 0usize;
                        let mut cycle = false;
                        while cur >= num_imports && steps <= nd {
                            let cd = (cur - num_imports) as usize;
                            if let Some(next) = forward_to[cd] {
                                if next == self_idx || next == cur {
                                    cycle = true;
                                    break;
                                }
                                cur = next;
                                steps += 1;
                            } else {
                                break;
                            }
                        }
                        forward_to[d] = if cycle || steps > nd || cur == self_idx { None } else { Some(cur) };
                    }
                }
            }

            let mut seen: FxHashMap<(u32, &[u8]), usize> = FxHashMap::default();
            let mut keep_order: Vec<usize> = Vec::with_capacity(nd);
            let mut def_new_idx: Vec<u32> = vec![0; nd];
            let mut removed = vec![false; nd];
            let mut folded = false;
            for d in 0..nd {
                if forward_to[d].is_some() {
                    removed[d] = true;
                    folded = true;
                    continue;
                }
                let key = (func_types[d], bodies[d].as_slice());
                if pinned[d] {
                    let new_d = keep_order.len();
                    keep_order.push(d);
                    def_new_idx[d] = num_imports + new_d as u32;
                    seen.entry(key).or_insert(new_d);
                } else if let Some(&new_d) = seen.get(&key) {
                    def_new_idx[d] = num_imports + new_d as u32;
                    removed[d] = true;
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
            for d in 0..nd {
                if let Some(target) = forward_to[d] {
                    def_new_idx[d] = if target < num_imports {
                        target
                    } else {
                        def_new_idx[(target - num_imports) as usize]
                    };
                }
            }
            let mut func_map: Vec<u32> = Vec::with_capacity(num_imports as usize + nd);
            for i in 0..num_imports {
                func_map.push(i);
            }
            func_map.extend_from_slice(&def_new_idx);
            let old_lens: Vec<usize> = keep_order.iter().map(|&old_d| bodies[old_d].len()).collect();
            let mut called_removed = vec![false; keep_order.len()];
            for (new_d, &old_d) in keep_order.iter().enumerate() {
                let mut hit = false;
                visit_body_func_refs(&bodies[old_d], |_op, idx| {
                    if idx >= num_imports {
                        let td = (idx - num_imports) as usize;
                        if td < nd && removed[td] {
                            hit = true;
                        }
                    }
                })?;
                called_removed[new_d] = hit;
            }
            apply_remap(&func_map, &keep_order, &mut func_types, bodies, &mut exports, &mut start_fn, &mut elems)?;
            pinned = keep_order.iter().map(|&old_d| pinned[old_d]).collect();
            memo.remap(&keep_order);
            for new_d in 0..keep_order.len() {
                if called_removed[new_d] {
                    memo.bump(new_d, false);
                } else if bodies[new_d].len() != old_lens[new_d] {
                    memo.body_opt_done[new_d] = false;
                }
            }
            any_changed = true;
            outer_changed = true;
        }

        // Pass 3b: Trailing unused-parameter trimming on unpinned direct-only
        // defined functions whose reduced signature already exists in Section 1.
        if let (Some(sigs), Some(t_arities)) = (&type_sigs, &type_arities)
            && imp_func_types.len() == num_imports as usize
        {
            let nd = bodies.len();
            let mut has_funcref = vec![false; nd];
            let mut callers_of: Vec<Vec<usize>> = vec![Vec::new(); nd];
            let mut calls_self = vec![false; nd];
            for (cd, body) in bodies.iter().enumerate() {
                visit_body_func_refs(body, |op, idx| {
                    if idx >= num_imports {
                        let td = (idx - num_imports) as usize;
                        if td < nd {
                            if op == 0xD2 {
                                has_funcref[td] = true;
                            } else if td == cd {
                                calls_self[td] = true;
                            } else if callers_of[td].last() != Some(&cd) {
                                callers_of[td].push(cd);
                            }
                        }
                    }
                })?;
            }
            if let Some(s) = start_fn
                && s >= num_imports
                && ((s - num_imports) as usize) < nd
            {
                has_funcref[(s - num_imports) as usize] = true;
            }

            let mut trimmed_any = false;
            for d in 0..nd {
                if pinned[d] || has_funcref[d] || calls_self[d] || callers_of[d].is_empty() {
                    continue;
                }
                let mut callers_sig: SmallVec<[(u32, u32); 4]> = callers_of[d]
                    .iter()
                    .map(|&cd| (memo.func_ids[cd], memo.func_vers[cd]))
                    .collect();
                callers_sig.sort_unstable();
                let trim_key = (memo.func_ids[d], memo.func_vers[d], callers_sig);
                if memo.rejected_trim.contains(&trim_key) {
                    continue;
                }
                let tidx = func_types[d] as usize;
                let Some((params, results)) = sigs.get(tidx) else { continue };
                let Some(max_k) = crate::peephole::trailing_unused_params(&bodies[d], params.len(), t_arities) else {
                    memo.rejected_trim.insert(trim_key);
                    continue;
                };
                if max_k == 0 {
                    memo.rejected_trim.insert(trim_key);
                    continue;
                }
                // Pick the largest `k` whose trimmed signature already exists in Type section.
                let mut found = None;
                for k in (1..=max_k).rev() {
                    if let Some(&new_tidx) = sig_lookup.get(&(&params[..params.len() - k], results.as_slice())) {
                        found = Some((k, new_tidx));
                        break;
                    }
                }
                let Some((drop_k, new_tidx)) = found else {
                    memo.rejected_trim.insert(trim_key);
                    continue;
                };
                let Some(new_callee) = crate::peephole::drop_trailing_params(&bodies[d], params.len(), drop_k, t_arities) else {
                    memo.rejected_trim.insert(trim_key);
                    continue;
                };

                // Build updated func_arities for re-optimizing callers.
                let mut updated_def_types = func_types.clone();
                updated_def_types[d] = new_tidx;
                let Some(updated_arities) = build_func_arities(&imp_func_types, &updated_def_types, t_arities) else {
                    continue;
                };

                let target_f = num_imports + d as u32;
                let mut new_callers: Vec<(usize, Vec<u8>)> = Vec::with_capacity(callers_of[d].len());
                let mut delta: isize = new_callee.len() as isize - bodies[d].len() as isize;
                let mut ok = true;
                for &cd in &callers_of[d] {
                    let ctidx = func_types[cd] as usize;
                    let Some((cparams, cresults)) = sigs.get(ctidx) else {
                        ok = false;
                        break;
                    };
                    let Some(new_c) = crate::peephole::insert_drops_before_calls(
                        &bodies[cd],
                        target_f,
                        drop_k,
                        cparams,
                        cresults,
                        t_arities,
                        &updated_arities,
                    ) else {
                        ok = false;
                        break;
                    };
                    delta += new_c.len() as isize - bodies[cd].len() as isize;
                    new_callers.push((cd, new_c));
                }
                if !ok {
                    memo.rejected_trim.insert(trim_key);
                    continue;
                }
                // Credit deletion of `d` if trimming turns it into an exact forwarding trampoline.
                let new_nparams = params.len() - drop_k;
                if let Some(fwd_tgt) = crate::peephole::exact_forwarding_target(&new_callee, new_nparams) {
                    let tgt_ty = if (fwd_tgt as usize) < imp_func_types.len() {
                        Some(imp_func_types[fwd_tgt as usize])
                    } else {
                        func_types.get(fwd_tgt as usize - imp_func_types.len()).copied()
                    };
                    if fwd_tgt != target_f && tgt_ty == Some(new_tidx) {
                        delta -= new_callee.len() as isize + 2;
                    }
                }
                if delta < 0 {
                    func_types[d] = new_tidx;
                    bodies[d] = new_callee;
                    memo.bump(d, false);
                    for (cd, nb) in new_callers {
                        bodies[cd] = nb;
                        memo.bump(cd, false);
                    }
                    trimmed_any = true;
                    any_changed = true;
                    outer_changed = true;
                    break; // Re-run Pass 3a ICF/trampoline cleanup immediately before trimming more.
                }
                memo.rejected_trim.insert(trim_key);
            }
            if trimmed_any {
                continue;
            }
        }

        // Pass 3c: Bottom-up single-caller unpinned function inlining.
        if let (Some(sigs), Some(t_arities)) = (&type_sigs, &type_arities)
            && imp_func_types.len() == num_imports as usize
        {
            let nd = bodies.len();
            let mut direct_calls = vec![0u32; nd];
            let mut sole_caller = vec![usize::MAX; nd];
            let mut non_inlineable_ref = vec![false; nd];
            for (cd, body) in bodies.iter().enumerate() {
                visit_body_func_refs(body, |op, idx| {
                    if idx >= num_imports {
                        let td = (idx - num_imports) as usize;
                        if td < nd {
                            if op == 0x10 {
                                direct_calls[td] = direct_calls[td].saturating_add(1);
                                sole_caller[td] = cd;
                            } else {
                                non_inlineable_ref[td] = true;
                            }
                        }
                    }
                })?;
            }
            if let Some(s) = start_fn
                && s >= num_imports
                && ((s - num_imports) as usize) < nd
            {
                non_inlineable_ref[(s - num_imports) as usize] = true;
            }

            let has_roots = exports.is_some() || start_fn.is_some();
            let f_arities_opt = build_func_arities(&imp_func_types, &func_types, t_arities);
            let mut eligible = vec![false; nd];
            let mut callee_locs = vec![0usize; nd];
            if let Some(ref f_arities) = f_arities_opt {
                for d in 0..nd {
                    if pinned[d] || non_inlineable_ref[d] || direct_calls[d] != 1 || sole_caller[d] == d {
                        continue;
                    }
                    let tidx = func_types[d] as usize;
                    let Some((params, results)) = sigs.get(tidx) else { continue };
                    let Some((clocs, cinstrs)) =
                        crate::peephole::is_inlineable_callee(&bodies[d], results.len(), t_arities, f_arities)
                    else {
                        continue;
                    };
                    if !has_roots && (params.is_empty() || cinstrs < 3) {
                        continue;
                    }
                    eligible[d] = true;
                    callee_locs[d] = clocs;
                }
            }

            // Restrict first pass to leaves of the single-caller DAG so we
            // inline bottom-up and never inline a mutual recursion cycle. If no
            // leaf can be inlined, fall back to any non-cyclic eligible callee
            // (taking at most one per round whose caller is not also being
            // inlined).
            let mut is_parent_of_eligible = vec![false; nd];
            for d in 0..nd {
                if eligible[d] {
                    is_parent_of_eligible[sole_caller[d]] = true;
                }
            }
            let is_in_cycle = |start: usize| {
                let mut cur = start;
                for _ in 0..=nd {
                    if !eligible[cur] {
                        return false;
                    }
                    cur = sole_caller[cur];
                    if cur == start {
                        return true;
                    }
                }
                true
            };
            let mut by_caller: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
            for d in 0..nd {
                if eligible[d] && !is_parent_of_eligible[d] {
                    by_caller.entry(sole_caller[d]).or_default().push(d);
                }
            }
            let mut fallback_cands: Vec<usize> = Vec::new();
            for d in 0..nd {
                if eligible[d] && is_parent_of_eligible[d] && !is_in_cycle(d) {
                    fallback_cands.push(d);
                }
            }

            if (!by_caller.is_empty() || !fallback_cands.is_empty())
                && let Some(f_arities) = f_arities_opt
            {
                let mut inlined = vec![false; nd];
                let mut any_inlined = false;
                let mut caller_list: Vec<usize> = by_caller.keys().copied().collect();
                caller_list.sort_unstable();

                let make_batch_key = |caller_id: u32, caller_ver: u32, ds: &[usize]| -> InlineBatchRejectKey {
                    let mut sig: SmallVec<[(u32, u32); 4]> =
                        ds.iter().map(|&d| (memo.func_ids[d], memo.func_vers[d])).collect();
                    sig.sort_unstable();
                    (caller_id, caller_ver, sig)
                };

                let mut caller_jobs: Vec<(usize, Vec<usize>)> = Vec::with_capacity(caller_list.len());
                let mut caller_bytes = 0usize;
                for cd in caller_list {
                    let caller_id = memo.func_ids[cd];
                    let caller_ver = memo.func_vers[cd];
                    let mut cands = by_caller.remove(&cd).unwrap();
                    // Never prune `cands` before the batch fast path: a callee
                    // rejected alone may still succeed when batch-inlined with
                    // sibling leaves, so pruning here would break idempotency.
                    let all_singles_rejected = cands.iter().all(|&d| {
                        memo.rejected_inline
                            .contains(&(caller_id, caller_ver, memo.func_ids[d], memo.func_vers[d]))
                    });
                    let skip = if cands.len() == 1 {
                        all_singles_rejected
                    } else {
                        all_singles_rejected
                            && memo.rejected_inline_batch.contains(&make_batch_key(caller_id, caller_ver, &cands))
                    };
                    if !skip {
                        cands.sort_by_key(|&d| (bodies[d].len(), d));
                        caller_bytes += bodies[cd].len();
                        caller_jobs.push((cd, cands));
                    }
                }

                struct CallerInlineResult {
                    cd: usize,
                    new_body: Option<Vec<u8>>,
                    body_opt_done: bool,
                    inlined_ds: Vec<usize>,
                    rejected: Vec<(u32, u32, u32, u32)>,
                    rejected_batch: Option<InlineBatchRejectKey>,
                    new_ver: u32,
                }

                let run_caller_job = |cd: usize, cands: &[usize]| -> CallerInlineResult {
                    let caller_id = memo.func_ids[cd];
                    let mut cur_ver = memo.func_vers[cd];
                    let mut inlined_ds: Vec<usize> = Vec::new();
                    let mut rejected: Vec<(u32, u32, u32, u32)> = Vec::new();
                    let mut rejected_batch: Option<InlineBatchRejectKey> = None;
                    let ctidx = func_types[cd] as usize;
                    let Some((cparams, cresults)) = sigs.get(ctidx) else {
                        return CallerInlineResult {
                            cd,
                            new_body: None,
                            body_opt_done: false,
                            inlined_ds,
                            rejected,
                            rejected_batch,
                            new_ver: cur_ver,
                        };
                    };
                    let Some(mut cur_locs) = crate::peephole::body_local_count(&bodies[cd]) else {
                        return CallerInlineResult {
                            cd,
                            new_body: None,
                            body_opt_done: false,
                            inlined_ds,
                            rejected,
                            rejected_batch,
                            new_ver: cur_ver,
                        };
                    };

                    let mut cur_body = bodies[cd].clone();
                    let mut caller_changed = false;
                    let mut body_opt_done = false;
                    // Fast path: when a caller has >= 2 leaf callees that fit
                    // within the local budget together, try batch-inlining all
                    // of them in a single `optimize_body` pass first (avoids
                    // re-optimizing large callers O(k) times).
                    let mut batch_ok = false;
                    if cands.len() >= 2 {
                        let bkey = make_batch_key(caller_id, cur_ver, cands);
                        if !memo.rejected_inline_batch.contains(&bkey) {
                            let mut batch_map: FxHashMap<u32, crate::peephole::InlineCallee<'_>> =
                                FxHashMap::default();
                            let mut batch_ds: Vec<usize> = Vec::new();
                            let mut added_locs = 0usize;
                            let mut added_body_bytes = 0usize;
                            let mut uleb_extra_sum = 0usize;
                            for &d in cands {
                                let dtidx = func_types[d] as usize;
                                let Some((dparams, dresults)) = sigs.get(dtidx) else { continue };
                                if cparams.len() + cur_locs + added_locs + dparams.len() + callee_locs[d] > 240 {
                                    continue;
                                }
                                let f_idx = num_imports + d as u32;
                                batch_map.insert(f_idx, (bodies[d].as_slice(), dparams.as_slice(), dresults.as_slice()));
                                batch_ds.push(d);
                                added_locs += dparams.len() + callee_locs[d];
                                added_body_bytes += bodies[d].len() + 1;
                                uleb_extra_sum += if f_idx < 128 { 0 } else if f_idx < 16384 { 1 } else { 2 };
                            }
                            if batch_ds.len() >= 2
                                && let Some((new_body, new_locs, optimized)) = crate::peephole::inline_callees_into(
                                    &cur_body,
                                    cparams,
                                    cresults,
                                    &batch_map,
                                    t_arities,
                                    &f_arities,
                                )
                            {
                                let sum_callee_locs: usize = batch_ds.iter().map(|&d| callee_locs[d]).sum();
                                let budget = cur_body.len().saturating_sub(uleb_extra_sum) + added_body_bytes;
                                let locs_ok = new_locs <= cur_locs + sum_callee_locs
                                    && (new_locs <= 120 || new_locs <= cur_locs);
                                if new_body.len() < budget && locs_ok {
                                    cur_body = new_body;
                                    cur_locs = new_locs;
                                    cur_ver = cur_ver.wrapping_add(1);
                                    caller_changed = true;
                                    body_opt_done = optimized;
                                    inlined_ds.extend_from_slice(&batch_ds);
                                    batch_ok = batch_ds.len() == cands.len();
                                }
                            }
                            if !caller_changed {
                                rejected_batch = Some(bkey);
                            }
                        }
                    }

                    if !batch_ok {
                        for &d in cands {
                            if inlined_ds.contains(&d) {
                                continue;
                            }
                            let inline_key = (caller_id, cur_ver, memo.func_ids[d], memo.func_vers[d]);
                            if memo.rejected_inline.contains(&inline_key) {
                                continue;
                            }
                            let dtidx = func_types[d] as usize;
                            let Some((dparams, dresults)) = sigs.get(dtidx) else { continue };
                            if cparams.len() + cur_locs + dparams.len() + callee_locs[d] > 240 {
                                rejected.push(inline_key);
                                continue;
                            }
                            let f_idx = num_imports + d as u32;
                            let mut one: FxHashMap<u32, crate::peephole::InlineCallee<'_>> =
                                FxHashMap::default();
                            one.insert(f_idx, (bodies[d].as_slice(), dparams.as_slice(), dresults.as_slice()));
                            let Some((new_body, new_locs, optimized)) = crate::peephole::inline_callees_into(
                                &cur_body,
                                cparams,
                                cresults,
                                &one,
                                t_arities,
                                &f_arities,
                            ) else {
                                rejected.push(inline_key);
                                continue;
                            };
                            let uleb_extra = if f_idx < 128 {
                                0
                            } else if f_idx < 16384 {
                                1
                            } else {
                                2
                            };
                            let budget = cur_body.len().saturating_sub(uleb_extra) + bodies[d].len() + 1;
                            let locs_ok = new_locs <= cur_locs + callee_locs[d] && (new_locs <= 120 || new_locs <= cur_locs);
                            if new_body.len() < budget && locs_ok {
                                cur_body = new_body;
                                cur_locs = new_locs;
                                cur_ver = cur_ver.wrapping_add(1);
                                caller_changed = true;
                                body_opt_done = optimized;
                                inlined_ds.push(d);
                            } else {
                                rejected.push(inline_key);
                            }
                        }
                    }
                    CallerInlineResult {
                        cd,
                        new_body: caller_changed.then_some(cur_body),
                        body_opt_done,
                        inlined_ds,
                        rejected,
                        rejected_batch,
                        new_ver: cur_ver,
                    }
                };

                let nthreads = forge_ir::threads::limit().min(caller_jobs.len());
                let job_results: Vec<CallerInlineResult> = if nthreads <= 1 || caller_jobs.len() < 2 || caller_bytes < 8_192 {
                    caller_jobs.iter().map(|(cd, cands)| run_caller_job(*cd, cands)).collect()
                } else {
                    let mut order: Vec<usize> = (0..caller_jobs.len()).collect();
                    order.sort_unstable_by_key(|&j| (std::cmp::Reverse(bodies[caller_jobs[j].0].len()), j));
                    let slots: Vec<std::sync::Mutex<Option<CallerInlineResult>>> =
                        (0..caller_jobs.len()).map(|_| std::sync::Mutex::new(None)).collect();
                    let next = std::sync::atomic::AtomicUsize::new(0);
                    forge_ir::threads::run(nthreads, || {
                        loop {
                            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if k >= order.len() {
                                break;
                            }
                            let j = order[k];
                            let (cd, ref cands) = caller_jobs[j];
                            *slots[j].lock().unwrap() = Some(run_caller_job(cd, cands));
                        }
                    });
                    slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
                };

                for res in job_results {
                    if let Some(bk) = res.rejected_batch {
                        memo.rejected_inline_batch.insert(bk);
                    }
                    for k in res.rejected {
                        memo.rejected_inline.insert(k);
                    }
                    if let Some(nb) = res.new_body {
                        bodies[res.cd] = nb;
                        memo.func_vers[res.cd] = res.new_ver;
                        memo.body_opt_done[res.cd] = res.body_opt_done;
                        for d in res.inlined_ds {
                            inlined[d] = true;
                        }
                        any_inlined = true;
                    }
                }

                // Fallback: if no leaf inlined, try non-leaf non-cyclic candidates
                // one at a time (inlining the first one that wins, then remapping).
                if !any_inlined && !fallback_cands.is_empty() {
                    fallback_cands.sort_by_key(|&d| (bodies[d].len(), d));
                    for d in fallback_cands {
                        let cd = sole_caller[d];
                        let inline_key = (memo.func_ids[cd], memo.func_vers[cd], memo.func_ids[d], memo.func_vers[d]);
                        if memo.rejected_inline.contains(&inline_key) {
                            continue;
                        }
                        let ctidx = func_types[cd] as usize;
                        let dtidx = func_types[d] as usize;
                        let (Some((cparams, cresults)), Some((dparams, dresults))) = (sigs.get(ctidx), sigs.get(dtidx)) else {
                            continue;
                        };
                        let Some(cur_locs) = crate::peephole::body_local_count(&bodies[cd]) else {
                            continue;
                        };
                        if cparams.len() + cur_locs + dparams.len() + callee_locs[d] > 240 {
                            memo.rejected_inline.insert(inline_key);
                            continue;
                        }
                        let f_idx = num_imports + d as u32;
                        let mut one: FxHashMap<u32, crate::peephole::InlineCallee<'_>> =
                            FxHashMap::default();
                        one.insert(f_idx, (bodies[d].as_slice(), dparams.as_slice(), dresults.as_slice()));
                        let Some((new_body, new_locs, optimized)) = crate::peephole::inline_callees_into(
                            &bodies[cd],
                            cparams,
                            cresults,
                            &one,
                            t_arities,
                            &f_arities,
                        ) else {
                            memo.rejected_inline.insert(inline_key);
                            continue;
                        };
                        let uleb_extra = if f_idx < 128 {
                            0
                        } else if f_idx < 16384 {
                            1
                        } else {
                            2
                        };
                        let budget = bodies[cd].len().saturating_sub(uleb_extra) + bodies[d].len() + 1;
                        let locs_ok = new_locs <= cur_locs + callee_locs[d] && (new_locs <= 120 || new_locs <= cur_locs);
                        if new_body.len() < budget && locs_ok {
                            bodies[cd] = new_body;
                            memo.bump(cd, optimized);
                            inlined[d] = true;
                            any_inlined = true;
                            break;
                        }
                        memo.rejected_inline.insert(inline_key);
                    }
                }

                if any_inlined {
                    let mut keep_order: Vec<usize> = Vec::with_capacity(nd);
                    let mut def_new_idx: Vec<u32> = vec![0; nd];
                    for d in 0..nd {
                        if !inlined[d] {
                            let new_d = keep_order.len();
                            keep_order.push(d);
                            def_new_idx[d] = num_imports + new_d as u32;
                        }
                    }
                    let mut func_map: Vec<u32> = Vec::with_capacity(num_imports as usize + nd);
                    for i in 0..num_imports {
                        func_map.push(i);
                    }
                    func_map.extend_from_slice(&def_new_idx);
                    let old_lens: Vec<usize> = keep_order.iter().map(|&old_d| bodies[old_d].len()).collect();
                    apply_remap(&func_map, &keep_order, &mut func_types, bodies, &mut exports, &mut start_fn, &mut elems)?;
                    pinned = keep_order.iter().map(|&old_d| pinned[old_d]).collect();
                    memo.remap(&keep_order);
                    for (new_d, &old_len) in old_lens.iter().enumerate() {
                        if bodies[new_d].len() != old_len {
                            memo.body_opt_done[new_d] = false;
                        }
                    }
                    any_changed = true;
                    outer_changed = true;
                }
            }
        }

        if !outer_changed {
            break;
        }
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
                    count_func_ref(f, num_imports, &mut freq);
                }
            }
        }
        // An export or the start function also names a function index, and its
        // LEB128 is as long as a call immediate of the same index.
        if let Some(exps) = &exports {
            for e in exps.iter().filter(|e| e.kind == 0x00) {
                count_func_ref(e.index, num_imports, &mut freq);
            }
        }
        if let Some(s) = start_fn {
            count_func_ref(s, num_imports, &mut freq);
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
            let old_lens: Vec<usize> = order.iter().map(|&old_d| bodies[old_d].len()).collect();
            apply_remap(&func_map, &order, &mut func_types, bodies, &mut exports, &mut start_fn, &mut elems)?;
            memo.remap(&order);
            for (new_d, &old_len) in old_lens.iter().enumerate() {
                if bodies[new_d].len() != old_len {
                    memo.body_opt_done[new_d] = false;
                }
            }
            any_changed = true;
        }
    }

    let mut commit = Vec::new();
    if any_changed {
        commit.push((func_pos, encode_function_section(&func_types)));
        if let (Some(pos), Some(exps)) = (export_pos, exports) {
            commit.push((pos, encode_exports(&exps)));
        }
        if let (Some(pos), Some(s)) = (start_pos, start_fn) {
            let mut buf = Vec::new();
            uleb(&mut buf, s as u64);
            commit.push((pos, buf));
        }
        if let (Some(pos), Some(segs)) = (elem_pos, elems) {
            commit.push((pos, encode_elems(&segs)));
        }
    }
    Some(commit)
}

// ------------------------------------------------------------------ body decoder / rewriter

/// A value type one byte encodes: the number and vector types, `funcref`,
/// `externref` and `exnref` (`0x69`, exception handling).
fn is_valtype(b: u8) -> bool {
    matches!(b, 0x7F | 0x7E | 0x7D | 0x7C | 0x7B | 0x70 | 0x6F | 0x69)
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
            // `0x0A`: `throw_ref`.
            0x00 | 0x01 | 0x05 | 0x0A | 0x0B | 0x0F | 0x1A | 0x1B | 0x45..=0xC4 | 0xD1 => {}
            0x02..=0x04 | 0x1F => {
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
                // `try_table`: its catch clauses, each a kind, a tag index
                // for `catch` and `catch_ref`, then a label.
                if op == 0x1F {
                    let n = r.u32().ok()?;
                    uleb(&mut o, n as u64);
                    for _ in 0..n {
                        let kind = r.byte().ok()?;
                        o.push(kind);
                        match kind {
                            0x00 | 0x01 => {
                                u32_!();
                                u32_!();
                            }
                            0x02 | 0x03 => u32_!(),
                            _ => return None,
                        }
                    }
                }
            }
            0x10 | 0x12 | 0xD2 => func_idx!(),
            // `0x08`: `throw` of a tag index.
            0x08 | 0x0C | 0x0D | 0x20..=0x26 | 0x3F | 0x40 => u32_!(),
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
                if !matches!(t, 0x70 | 0x6F | 0x69) {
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

/// Count one reference to function `f` in the frequency table.
fn count_func_ref(f: u32, num_imports: u32, freq: &mut [u32]) {
    if f >= num_imports {
        let d = (f - num_imports) as usize;
        if d < freq.len() {
            freq[d] = freq[d].saturating_add(1);
        }
    }
}

/// Count `call` / `return_call` / `ref.func` references to defined functions in
/// one decoded body.
fn count_func_refs(body: &[u8], num_imports: u32, freq: &mut [u32]) -> Option<()> {
    visit_body_func_refs(body, |_op, idx| {
        if idx >= num_imports {
            let d = (idx - num_imports) as usize;
            if d < freq.len() {
                freq[d] = freq[d].saturating_add(1);
            }
        }
    })
}

/// Visit every `call` (`0x10`), `return_call` (`0x12`), and `ref.func` (`0xD2`)
/// immediate in one decoded body.
fn visit_body_func_refs(body: &[u8], mut cb: impl FnMut(u8, u32)) -> Option<()> {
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
            0x00 | 0x01 | 0x05 | 0x0A | 0x0B | 0x0F | 0x1A | 0x1B | 0x45..=0xC4 | 0xD1 => {}
            0x02..=0x04 | 0x1F => {
                let b = *body.get(r.p)?;
                if b == 0x40 || is_valtype(b) {
                    r.p += 1;
                } else {
                    r.sleb().ok()?;
                }
                if op == 0x1F {
                    let n = r.u32().ok()?;
                    for _ in 0..n {
                        match r.byte().ok()? {
                            0x00 | 0x01 => {
                                r.u32().ok()?;
                            }
                            0x02 | 0x03 => {}
                            _ => return None,
                        }
                        r.u32().ok()?;
                    }
                }
            }
            0x10 | 0x12 | 0xD2 => {
                let idx = r.u32().ok()?;
                cb(op, idx);
            }
            0x08 | 0x0C | 0x0D | 0x20..=0x26 | 0x3F | 0x40 => {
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

/// Verify that a function body decodes cleanly and no `br`, `br_if`,
/// `br_table` or `try_table` catch clause targets an `if` label. Binaryen
/// 129's `IRBuilder` leaves an `if ... else ... end` targeted by a branch
/// with an unset `end` span (`0`) when wrapping it in a labeled block,
/// aborting `wasm-opt --debuginfo` once two such `if`s exist in a module
/// (and `walrus` / `wasm-bindgen --keep-debug` materializes empty `else`
/// arms on `if ... end`).
#[cfg(any(debug_assertions, test))]
pub(crate) fn check_no_branch_to_if(body: &[u8]) -> Result<(), String> {
    let mut r = Reader { b: body, p: 0 };
    let groups = r.u32()?;
    for _ in 0..groups {
        r.u32()?;
        let t = r.byte()?;
        if !is_valtype(t) {
            return Err(format!("invalid local valtype 0x{t:02x}"));
        }
    }
    macro_rules! skip_memarg {
        () => {{
            let align = r.u32()?;
            if align & 0x40 != 0 {
                r.u32()?;
            }
            r.u64()?;
        }};
    }
    // Control-flow stack: `0x00` = function body, `0x02` = block, `0x03` = loop, `0x04` = if,
    // `0x1F` = try_table.
    let mut stack: Vec<(u8, usize)> = vec![(0x00, 0)];
    let check_target = |stack: &[(u8, usize)], op_name: &str, op_off: usize, depth: u32| -> Result<(), String> {
        let Some(idx) = stack.len().checked_sub(1 + depth as usize) else {
            return Err(format!("{op_name} {depth} at offset {op_off} exceeds label stack depth {}", stack.len()));
        };
        if stack[idx].0 == 0x04 {
            return Err(format!(
                "{op_name} {depth} at offset {op_off} targets `if` opened at offset {}",
                stack[idx].1
            ));
        }
        Ok(())
    };
    while !r.done() {
        let off = r.p;
        let op = r.byte()?;
        match op {
            0x00 | 0x01 | 0x05 | 0x0A | 0x0F | 0x1A | 0x1B | 0x45..=0xC4 | 0xD1 => {}
            0x0B => {
                stack.pop().ok_or_else(|| format!("unmatched `end` at offset {off}"))?;
            }
            0x02..=0x04 | 0x1F => {
                let b = *body.get(r.p).ok_or_else(|| "truncated blocktype".to_string())?;
                if b == 0x40 || is_valtype(b) {
                    r.p += 1;
                } else {
                    r.sleb()?;
                }
                // The labels of a `try_table`'s catch clauses count from
                // outside it: they are checked before its own frame exists.
                if op == 0x1F {
                    let n = r.u32()?;
                    for _ in 0..n {
                        match r.byte()? {
                            0x00 | 0x01 => {
                                r.u32()?;
                            }
                            0x02 | 0x03 => {}
                            kind => return Err(format!("unknown catch clause kind 0x{kind:02x} at offset {off}")),
                        }
                        let d = r.u32()?;
                        check_target(&stack, "try_table catch", off, d)?;
                    }
                }
                stack.push((op, off));
            }
            0x0C => {
                let d = r.u32()?;
                check_target(&stack, "br", off, d)?;
            }
            0x0D => {
                let d = r.u32()?;
                check_target(&stack, "br_if", off, d)?;
            }
            0x0E => {
                let n = r.u32()?;
                for _ in 0..=n {
                    let d = r.u32()?;
                    check_target(&stack, "br_table", off, d)?;
                }
            }
            0x08 | 0x10 | 0x12 | 0x20..=0x26 | 0x3F | 0x40 | 0xD2 => {
                r.u32()?;
            }
            0x11 | 0x13 => {
                r.u32()?;
                r.u32()?;
            }
            0x1C => {
                let n = r.u32()?;
                for _ in 0..n {
                    r.byte()?;
                }
            }
            0x28..=0x3E => skip_memarg!(),
            0x41 | 0x42 => {
                r.sleb()?;
            }
            0x43 => {
                r.take(4)?;
            }
            0x44 => {
                r.take(8)?;
            }
            0xD0 => {
                r.byte()?;
            }
            0xFC => {
                let sub = r.u32()?;
                match sub {
                    0..=7 => {}
                    9 | 11 | 13 | 15..=17 => {
                        r.u32()?;
                    }
                    8 | 10 | 12 | 14 => {
                        r.u32()?;
                        r.u32()?;
                    }
                    _ => return Err(format!("unknown 0xFC subopcode {sub}")),
                }
            }
            0xFD => {
                let sub = r.u32()?;
                match sub {
                    0..=11 | 92 | 93 => skip_memarg!(),
                    12 | 13 => {
                        r.take(16)?;
                    }
                    21..=34 => {
                        r.byte()?;
                    }
                    84..=91 => {
                        skip_memarg!();
                        r.byte()?;
                    }
                    14..=20 | 35..=83 | 94..=0x113 => {}
                    _ => return Err(format!("unknown 0xFD subopcode {sub}")),
                }
            }
            0xFE => {
                let sub = r.u32()?;
                match sub {
                    0x03 => {
                        r.byte()?;
                    }
                    0x00..=0x02 | 0x10..=0x4E => skip_memarg!(),
                    _ => return Err(format!("unknown 0xFE subopcode {sub}")),
                }
            }
            _ => return Err(format!("unknown opcode 0x{op:02x} at offset {off}")),
        }
    }
    if !stack.is_empty() {
        return Err(format!("unclosed control frames at end of body: {stack:?}"));
    }
    Ok(())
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
            if i == 9 && (b & 0x7F) > 1 {
                return Err("u64 LEB128 out of range".into());
            }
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
        for last in [0x02, 0x7F] {
            let mut overflow = vec![0x80; 9];
            overflow.push(last);
            assert_eq!(
                Reader { b: &overflow, p: 0 }.u64().unwrap_err(),
                "u64 LEB128 out of range"
            );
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

    /// The cleanup-pad shape of exception handling, with the relocatable
    /// (padded) immediates of an object file: one `exnref` local;
    /// `block; block (result exnref); try_table (catch_all_ref 0);
    /// call 3; br 2; end; unreachable; end; local.set 0; local.get 0;
    /// throw_ref; end`, then a `try_table` of both tag clauses around a
    /// `throw`, and `ref.null exn; drop`.
    fn eh_body(pad: bool) -> Vec<u8> {
        let idx = |v: u32| if pad { padded5(v) } else { vec![v as u8] };
        let mut body = vec![0x01, 0x01, 0x69];
        body.extend([0x02, 0x40, 0x02, 0x69, 0x1F, 0x40, 0x01, 0x03, 0x00]);
        body.push(0x10);
        body.extend(idx(3));
        body.extend([0x0C, 0x02, 0x0B, 0x00, 0x0B, 0x21, 0x00, 0x20, 0x00, 0x0A, 0x0B]);
        // try_table (result i32) (catch 5 0) (catch_ref 6 0): i32.const 7; throw 5; end; drop
        body.extend([0x1F, 0x7F, 0x02, 0x00]);
        body.extend(idx(5));
        body.extend([0x00, 0x01]);
        body.extend(idx(6));
        body.extend([0x00, 0x41, 0x07, 0x08]);
        body.extend(idx(5));
        body.extend([0x0B, 0x1A]);
        // try_table (catch_all 0): end; ref.null exn; drop
        body.extend([0x1F, 0x40, 0x01, 0x02, 0x00, 0x0B, 0xD0, 0x69, 0x1A, 0x0B]);
        body
    }

    #[test]
    fn decodes_and_unpads_exception_handling_opcodes() {
        let m = module(&[(1, vec![0x01, 0x60, 0, 0]), (10, code(&[eh_body(true)]))]);
        let s = shrink_wasm(&m).unwrap();
        let want_body = eh_body(false);
        // The call and the three tag indices lost their padding: the body
        // was decoded to its end, not copied.
        assert_eq!(want_body.len(), eh_body(true).len() - 4 * 4);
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
        for pad in [false, true] {
            assert_eq!(rewrite_body(&eh_body(pad), None, None).unwrap(), want_body);
        }
    }

    #[test]
    fn exception_handling_opcodes_keep_index_remapping_and_counting() {
        // `try_table (type 1) (catch 4 0)`: call 2; return_call 1; throw 4; end
        let body = vec![0x00, 0x1F, 0x01, 0x01, 0x00, 0x04, 0x00, 0x10, 0x02, 0x12, 0x01, 0x08, 0x04, 0x0B, 0x0B];
        // The block type and both callees are remapped; the tag is not.
        let out = rewrite_body(&body, Some(&[9, 3]), Some(&[7, 6, 5])).unwrap();
        assert_eq!(out, [0x00, 0x1F, 0x03, 0x01, 0x00, 0x04, 0x00, 0x10, 0x05, 0x12, 0x06, 0x08, 0x04, 0x0B, 0x0B]);
        assert!(rewrite_body(&body, Some(&[9]), None).is_none(), "block type out of the map");
        // References after the exception-handling instructions are counted.
        let mut freq = [0u32; 4];
        count_func_refs(&body, 1, &mut freq).unwrap();
        assert_eq!(freq, [1, 1, 0, 0]);
        let mut freq = [0u32; 4];
        count_func_refs(&eh_body(false), 0, &mut freq).unwrap();
        assert_eq!(freq, [0, 0, 0, 1]);

        // A clause kind that does not exist, and a truncated clause list.
        let unknown_kind = [0x00, 0x1F, 0x40, 0x01, 0x04, 0x00, 0x0B, 0x0B];
        assert!(rewrite_body(&unknown_kind, None, None).is_none());
        assert!(count_func_refs(&unknown_kind, 0, &mut freq).is_none());
        let truncated = [0x00, 0x1F, 0x40, 0x02, 0x02, 0x00];
        assert!(rewrite_body(&truncated, None, None).is_none());
        assert!(count_func_refs(&truncated, 0, &mut freq).is_none());
        // The legacy proposal's opcodes stay unknown.
        for legacy in [0x06, 0x07, 0x09, 0x18, 0x19] {
            assert!(rewrite_body(&[0x00, legacy, 0x40, 0x0B, 0x0B], None, None).is_none(), "{legacy:#04x}");
        }
    }

    #[test]
    fn branch_check_reads_exception_handling_opcodes() {
        for pad in [false, true] {
            check_no_branch_to_if(&eh_body(pad)).unwrap();
        }
        // `throw`, `throw_ref` and an `exnref` local on their own.
        check_no_branch_to_if(&[0x01, 0x02, 0x69, 0x20, 0x00, 0x0A, 0x41, 0x00, 0x08, 0x00, 0x0B]).unwrap();
        // A `try_table` is a frame `end` closes, and a branch may target it.
        check_no_branch_to_if(&[0x00, 0x1F, 0x40, 0x00, 0x0C, 0x00, 0x0B, 0x0B]).unwrap();
        assert!(check_no_branch_to_if(&[0x00, 0x1F, 0x40, 0x00, 0x0B]).unwrap_err().contains("unclosed"));

        // A catch label counts from outside the `try_table`: label 0 is the
        // `if` here, which no branch may target...
        let to_if = [0x00, 0x41, 0x01, 0x04, 0x40, 0x1F, 0x40, 0x01, 0x02, 0x00, 0x0B, 0x0B, 0x0B];
        let err = check_no_branch_to_if(&to_if).unwrap_err();
        assert!(err.contains("try_table catch 0") && err.contains("targets `if`"), "{err}");
        // ...and label 1 is the function body.
        let mut to_func = to_if;
        to_func[9] = 0x01;
        check_no_branch_to_if(&to_func).unwrap();
        // With a tag: the label is the second immediate of the clause.
        let tagged = [0x00, 0x41, 0x01, 0x04, 0x40, 0x1F, 0x40, 0x01, 0x00, 0x01, 0x00, 0x0B, 0x0B, 0x0B];
        assert!(check_no_branch_to_if(&tagged).unwrap_err().contains("targets `if`"));
        // The `try_table` itself is not one of its clauses' labels.
        let too_deep = [0x00, 0x1F, 0x40, 0x01, 0x03, 0x01, 0x0B, 0x0B];
        assert!(check_no_branch_to_if(&too_deep).unwrap_err().contains("exceeds label stack depth"));

        let unknown_kind = [0x00, 0x1F, 0x40, 0x01, 0x04, 0x00, 0x0B, 0x0B];
        assert!(check_no_branch_to_if(&unknown_kind).unwrap_err().contains("unknown catch clause kind 0x04"));
        assert!(check_no_branch_to_if(&[0x00, 0x1F, 0x40, 0x02, 0x02, 0x00]).is_err());
        // The legacy proposal's `try` stays unknown.
        assert!(check_no_branch_to_if(&[0x00, 0x06, 0x40, 0x0B, 0x0B]).unwrap_err().contains("unknown opcode 0x06"));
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
        // f2 calls f1 and is exported; the element segment declares f0.
        let types = vec![2, 0x60, 0, 1, 0x7F, 0x60, 0, 1, 0x7F];
        let funcs = vec![3, 0, 1, 1];
        let table = vec![1, 0x70, 0x01, 2, 2]; // 2-slot funcref table
        let mut exports = vec![2];
        // export "a" -> func 0, export "b" -> func 2 (remapped to 1); direct-only func 1 folds to 0
        exports.extend_from_slice(&[1, b'a', 0, 0, 1, b'b', 0, 2]);
        let elem = vec![1, 0, 0x41, 0, 0x0B, 1, 0]; // offset 0: [f0]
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
    fn type_indexed_name_subsections_disable_type_dedup() {
        let name = |id: u8, body: &[u8]| {
            let mut payload = vec![4];
            payload.extend_from_slice(b"name");
            payload.push(id);
            uleb(&mut payload, body.len() as u64);
            payload.extend_from_slice(body);
            payload
        };
        let types = vec![2, 0x60, 0, 0, 0x60, 0, 0];

        // Subsection 4 names type 1 as `T`. Deduplicating the two identical
        // types without rewriting this map would leave that index out of range.
        // Subsections 10 and 12 use indirect maps keyed in the same space;
        // empty maps exercise their guards without needing GC type declarations.
        for (id, body) in [(4, &[1, 1, 1, b'T'][..]), (10, &[0][..]), (12, &[0][..])] {
            let typed = module(&[(1, types.clone()), (0, name(id, body))]);
            let shrunk = shrink_wasm(&typed).unwrap();
            assert_eq!(shrunk, typed, "name subsection {id}");
            check_shrunk(&typed, &shrunk).unwrap();
        }

        // A function-name-only section does not refer to types, so it must not
        // disable the size optimization.
        let functions = module(&[(1, types), (0, name(1, &[0]))]);
        let expected = module(&[(1, vec![1, 0x60, 0, 0]), (0, name(1, &[0]))]);
        let shrunk = shrink_wasm(&functions).unwrap();
        assert_eq!(shrunk, expected);
        check_shrunk(&functions, &shrunk).unwrap();
    }

    #[test]
    fn body_peepholes_run_with_custom_sections() {
        let custom = |name: &[u8], rest: &[u8]| {
            let mut p = Vec::new();
            uleb(&mut p, name.len() as u64);
            p.extend_from_slice(name);
            p.extend_from_slice(rest);
            p
        };
        let name_sub = |id: u8, body: &[u8]| {
            let mut p = vec![id];
            uleb(&mut p, body.len() as u64);
            p.extend_from_slice(body);
            p
        };
        let types = vec![1, 0x60, 0, 0];
        let funcs = vec![1, 0];
        let body = vec![0, 0x01, 0x0B]; // nop; end
        let shrunk = vec![0, 0x0B];
        let module_with = |extra: Vec<u8>, body: &[u8]| {
            module(&[
                (1, types.clone()),
                (3, funcs.clone()),
                (10, encode_code_section(&[body.to_vec()])),
                (0, extra),
            ])
        };

        // An unrecognized custom section blocks whole-module remapping but
        // not purely per-body peepholes, and is copied verbatim.
        let meta = custom(b"custom_meta", b"payload");
        let m = module_with(meta.clone(), &body);
        let s = shrink_wasm(&m).unwrap();
        assert_eq!(s, module_with(meta, &shrunk));
        check_shrunk(&m, &s).unwrap();
        assert_eq!(shrink_wasm(&s).unwrap(), s, "idempotent");

        // A `name` section only naming functions (subsection 1) stays valid.
        let func_names = custom(b"name", &name_sub(1, &[0]));
        let m = module_with(func_names.clone(), &body);
        let s = shrink_wasm(&m).unwrap();
        assert_eq!(s, module_with(func_names, &shrunk));
        check_shrunk(&m, &s).unwrap();
        assert_eq!(shrink_wasm(&s).unwrap(), s, "idempotent");

        // Local names (2) or label names (3) would go stale: skip peepholes.
        for id in [2, 3] {
            let named = custom(b"name", &name_sub(id, &[0]));
            let m = module_with(named, &body);
            let s = shrink_wasm(&m).unwrap();
            assert_eq!(s, m, "name subsection {id}");
            check_shrunk(&m, &s).unwrap();
        }
    }

    #[test]
    fn icf_preserves_exported_function_identity() {
        let types = vec![1, 0x60, 0, 1, 0x7F];
        let funcs = vec![2, 0, 0];
        let exports = vec![2, 1, b'a', 0, 0, 1, b'b', 0, 1];
        let b0 = vec![0, 0x41, 42, 0x0B];
        let m = module(&[
            (1, types),
            (3, funcs),
            (7, exports),
            (10, code(&[b0.clone(), b0])),
        ]);
        let s = shrink_wasm(&m).unwrap();
        let out = outline(&s).unwrap();
        assert_eq!(out.export_funcs, vec![0, 1]);
        assert_eq!(out.funcs.len(), 2);
        assert_eq!(shrink_wasm(&s).unwrap(), s, "idempotent");
        check_shrunk(&m, &s).unwrap();
        if let Ok(st) = std::process::Command::new("node")
            .arg("-e")
            .arg("const b = Buffer.from(process.argv[1], 'hex'); if (!WebAssembly.validate(b)) process.exit(1); const i = new WebAssembly.Instance(new WebAssembly.Module(b)); if (i.exports.a === i.exports.b || i.exports.a() !== 42 || i.exports.b() !== 42) process.exit(2);")
            .arg(s.iter().map(|b| format!("{b:02x}")).collect::<String>())
            .status()
        {
            assert!(st.success(), "ICF merged two exported function identities");
        }
    }

    #[test]
    fn icf_preserves_element_function_identity() {
        let types = vec![1, 0x60, 0, 1, 0x7F];
        let funcs = vec![4, 0, 0, 0, 0];
        let table = vec![1, 0x70, 0x01, 2, 2];
        let exports = vec![1, 1, b't', 1, 0];
        let elem = vec![1, 0, 0x41, 0, 0x0B, 2, 0, 1];
        let b0 = vec![0, 0x41, 42, 0x0B];
        let b2 = vec![0, 0x41, 7, 0x0B];
        let m = module(&[
            (1, types),
            (3, funcs),
            (4, table),
            (7, exports),
            (9, elem),
            (10, code(&[b0.clone(), b0, b2.clone(), b2])),
        ]);
        let s = shrink_wasm(&m).unwrap();
        let out = outline(&s).unwrap();
        assert_eq!(out.elem_funcs, vec![0, 1]);
        assert_eq!(out.funcs.len(), 3, "direct-call-only duplicates should still fold");
        assert_eq!(shrink_wasm(&s).unwrap(), s, "idempotent");
        check_shrunk(&m, &s).unwrap();
        if let Ok(st) = std::process::Command::new("node")
            .arg("-e")
            .arg("const b = Buffer.from(process.argv[1], 'hex'); if (!WebAssembly.validate(b)) process.exit(1); const i = new WebAssembly.Instance(new WebAssembly.Module(b)); const t = i.exports.t; if (t.get(0) === t.get(1) || t.get(0)() !== 42 || t.get(1)() !== 42) process.exit(2);")
            .arg(s.iter().map(|b| format!("{b:02x}")).collect::<String>())
            .status()
        {
            assert!(st.success(), "ICF merged two element function identities");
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

    /// The module of `dedups_types_and_folds_identical_functions`, with
    /// `extra` sections inserted before the Export section.
    fn foldable(extra: &[(u8, Vec<u8>)], table: Vec<u8>) -> Vec<u8> {
        let types = vec![2, 0x60, 0, 1, 0x7F, 0x60, 0, 1, 0x7F];
        let funcs = vec![3, 0, 1, 1];
        let mut exports = vec![2];
        exports.extend_from_slice(&[1, b'a', 0, 0, 1, b'b', 0, 2]);
        let elem = vec![1, 0, 0x41, 0, 0x0B, 1, 0];
        let b0 = vec![0, 0x41, 42, 0x0B];
        let b2 = vec![0, 0x10, 1, 0x0B];
        let mut secs = vec![(1, types), (3, funcs), (4, table)];
        secs.extend(extra.iter().cloned());
        secs.extend([(7, exports), (9, elem), (10, code(&[b0.clone(), b0, b2]))]);
        module(&secs)
    }

    /// Function and Type sections of a shrunk module, as the input had them.
    fn type_and_func_sections_kept(m: &[u8], s: &[u8]) {
        let (a, b) = (outline(m).unwrap(), outline(s).unwrap());
        assert_eq!(a.types, b.types);
        assert_eq!(a.funcs, b.funcs);
        assert_eq!(a.export_funcs, b.export_funcs);
        check_shrunk(m, s).unwrap();
    }

    #[test]
    fn tag_section_disables_type_dedup_and_folding() {
        // Tag section (13, between Memory and Global): one tag of type 1.
        let m = foldable(&[(13, vec![1, 0, 1])], vec![1, 0x70, 0x01, 2, 2]);
        let s = shrink_wasm(&m).unwrap();
        type_and_func_sections_kept(&m, &s);
    }

    #[test]
    fn table_initializer_or_typed_reference_disables_folding() {
        // `0x40 0x00`: a table with an initializer expression (`ref.func 1`).
        let init = vec![1, 0x40, 0x00, 0x70, 0x01, 2, 2, 0xD2, 1, 0x0B];
        let m = foldable(&[], init);
        let s = shrink_wasm(&m).unwrap();
        type_and_func_sections_kept(&m, &s);
        // A table of `(ref null 0)`: a typed reference names type 0.
        let typed = vec![1, 0x63, 0x00, 0x01, 2, 2];
        let m = foldable(&[], typed);
        let s = shrink_wasm(&m).unwrap();
        type_and_func_sections_kept(&m, &s);
    }

    #[test]
    fn failed_fold_leaves_bodies_and_sections_untouched() {
        let m = foldable(&[], vec![1, 0x70, 0x01, 2, 2]);
        let mut r = Reader { b: &m, p: 8 };
        let mut sections = Vec::new();
        while !r.done() {
            let id = r.byte().unwrap();
            let n = r.u32().unwrap() as usize;
            sections.push((id, r.take(n).unwrap().to_vec()));
        }
        // An export naming a function past the end makes the remap fail
        // after ICF has already folded bodies in its work copy.
        let exports = sections.iter_mut().find(|(id, _)| *id == 7).unwrap();
        exports.1 = vec![1, 1, b'a', 0, 9];
        // One type for all three, as type dedup would leave them.
        sections.iter_mut().find(|(id, _)| *id == 3).unwrap().1 = vec![3, 0, 0, 0];
        let before = sections.clone();
        let mut bodies = vec![vec![0, 0x41, 42, 0x0B], vec![0, 0x41, 42, 0x0B], vec![0, 0x10, 1, 0x0B]];
        let bodies_before = bodies.clone();
        let mut memo = ShrinkMemo::new(bodies.len());
        assert!(fold_and_sort_funcs(&mut sections, &mut bodies, &mut memo).is_none());
        assert_eq!(sections, before);
        assert_eq!(bodies, bodies_before);
    }

    #[test]
    fn check_shrunk_accepts_shrink_output_and_catches_damage() {
        let m = foldable(&[], vec![1, 0x70, 0x01, 2, 2]);
        let s = shrink_wasm(&m).unwrap();
        check_shrunk(&m, &s).unwrap();
        check_shrunk(&m, &m).unwrap();
        // A body that calls a function past the end.
        let bad_call = module(&[
            (1, vec![1, 0x60, 0, 0]),
            (3, vec![1, 0]),
            (10, code(&[vec![0, 0x10, 7, 0x0B]])),
        ]);
        let good = module(&[(1, vec![1, 0x60, 0, 0]), (3, vec![1, 0]), (10, code(&[vec![0, 0x10, 0, 0x0B]]))]);
        assert!(check_shrunk(&good, &bad_call).is_err());
        // Bodies and functions out of step, a lost export, sections out of order.
        assert!(check_shrunk(&good, &module(&[(1, vec![1, 0x60, 0, 0]), (3, vec![2, 0, 0]), (10, code(&[vec![0, 0x0B]]))])).is_err());
        let exported = module(&[(1, vec![1, 0x60, 0, 0]), (3, vec![1, 0]), (7, vec![1, 1, b'f', 0, 0]), (10, code(&[vec![0, 0x0B]]))]);
        let unexported = module(&[(1, vec![1, 0x60, 0, 0]), (3, vec![1, 0]), (7, vec![0]), (10, code(&[vec![0, 0x0B]]))]);
        assert!(check_shrunk(&exported, &unexported).is_err());
        let swapped = module(&[(3, vec![1, 0]), (1, vec![1, 0x60, 0, 0]), (10, code(&[vec![0, 0x0B]]))]);
        assert!(check_shrunk(&good, &swapped).is_err());
        // A changed Memory section.
        let mem1 = module(&[(5, vec![1, 0, 1])]);
        let mem2 = module(&[(5, vec![1, 0, 2])]);
        assert!(check_shrunk(&mem1, &mem2).is_err());
        // A Type section that no longer parses would skip the type and
        // body index checks.
        let unparsed = module(&[(1, vec![1, 0x5F, 0, 0]), (3, vec![1, 7]), (10, code(&[vec![0, 0x10, 9, 0x0B]]))]);
        assert!(check_shrunk(&good, &unparsed).is_err());
        // Without a Type section, a function names a type past the end.
        let typeless = module(&[(3, vec![1, 0]), (10, code(&[vec![0, 0x0B]]))]);
        assert!(check_shrunk(&typeless, &typeless).is_err());
    }

    #[test]
    fn check_shrunk_reads_imported_globals() {
        // (import "m" "g" (global i32)) and (global (mut i64)).
        let globals = |t: u8, m: u8| module(&[(2, vec![2, 1, b'm', 1, b'g', 3, 0x7F, 0, 1, b'm', 1, b'h', 3, t, m])]);
        let ok = globals(0x7E, 1);
        check_shrunk(&ok, &ok).unwrap();
        // Not a value type, or a mutability flag that is neither 0 nor 1.
        assert!(check_shrunk(&ok, &globals(0x40, 0)).is_err());
        assert!(check_shrunk(&ok, &globals(0x7E, 2)).is_err());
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

    /// Folding one level of twin functions can make the next level identical,
    /// so ICF must iterate to a fixed point. It used to stop after four
    /// rounds, leaving a longer chain half folded: a second `shrink_wasm`
    /// then folded more, although the steps are documented as idempotent.
    #[test]
    fn icf_folds_a_chain_to_a_fixed_point() {
        let levels = 5u32;
        let nf = 2 * levels;
        let mut funcs = Vec::new();
        uleb(&mut funcs, nf as u64);
        funcs.extend(std::iter::repeat_n(0u8, nf as usize));
        let mut bodies = Vec::new();
        uleb(&mut bodies, nf as u64);
        for level in 0..levels {
            for copy in 0..2 {
                let mut b = vec![0u8]; // no locals
                if level == 0 {
                    b.extend_from_slice(&[0x41, 1, 0x0B]); // i32.const 1; end
                } else {
                    b.push(0x10); // call the twin `copy` of the level below
                    uleb(&mut b, (2 * (level - 1) + copy) as u64);
                    b.push(0x0B);
                }
                uleb(&mut bodies, b.len() as u64);
                bodies.extend_from_slice(&b);
            }
        }
        let m = module(&[(1, vec![1, 0x60, 0, 1, 0x7F]), (3, funcs), (10, bodies)]);
        let once = shrink_wasm(&m).unwrap();
        assert_eq!(outline(&once).unwrap().funcs.len(), levels as usize);
        assert_eq!(shrink_wasm(&once).unwrap(), once, "a second shrink must not fold more");
    }

    #[test]
    fn frequency_sort_counts_export_references() {
        // 129 functions: f0 calls f128, f128 is exported once and f127 is
        // exported a hundred times. Ranking only call and element references
        // puts f128 in the 1-byte index window and pushes f127 past index 127,
        // which lengthens all hundred export entries naming f127: the module
        // grew by 98 bytes. Counting export references keeps f127 in the
        // window and the module shrinks.
        let n = 129u32;
        let types = vec![1, 0x60, 0, 0];
        let mut funcs = Vec::new();
        uleb(&mut funcs, n as u64);
        funcs.extend(std::iter::repeat_n(0u8, n as usize));
        let mut bodies = Vec::new();
        for k in 0..n {
            let mut b = vec![0u8]; // no locals
            match k {
                0 => {
                    b.push(0x10); // call f128
                    uleb(&mut b, 128);
                }
                1..=127 => {
                    b.push(0x41); // i32.const k; drop
                    sleb(&mut b, k as i128);
                    b.push(0x1A);
                }
                _ => b.push(0x01), // nop
            }
            b.push(0x0B);
            bodies.push(b);
        }
        // Canonical body lengths, so the only size change comes from the sort.
        let mut code_sec = Vec::new();
        uleb(&mut code_sec, bodies.len() as u64);
        for b in &bodies {
            uleb(&mut code_sec, b.len() as u64);
            code_sec.extend_from_slice(b);
        }
        let mut exports = Vec::new();
        uleb(&mut exports, 101);
        for i in 0..100 {
            let name = format!("e{i:03}");
            uleb(&mut exports, name.len() as u64);
            exports.extend_from_slice(name.as_bytes());
            exports.push(0);
            uleb(&mut exports, 127);
        }
        uleb(&mut exports, 2);
        exports.extend_from_slice(b"zz");
        exports.push(0);
        uleb(&mut exports, 128);
        let m = module(&[(1, types), (3, funcs), (7, exports), (10, code_sec)]);
        let s = shrink_wasm(&m).unwrap();
        check_shrunk(&m, &s).unwrap();
        assert_eq!(shrink_wasm(&s).unwrap(), s, "frequency sorting must be idempotent");
        assert!(s.len() <= m.len(), "the shrinker grew the module: {} -> {} bytes", m.len(), s.len());
    }

    #[test]
    fn shrink_trims_trailing_unused_params_and_folds_trampoline() {
        // Type 0: (i32) -> i32, Type 1: (i32, i32, i32) -> i32.
        // f0 (exported, type 0): calls f1(p0, 99, 100) + calls f1(p0, 7, 8)
        // f1 (unpinned, type 1): ignores params 1 and 2, forwards to f2(p0)
        // f2 (exported, type 0): returns p0 + 1
        let types = vec![2, 0x60, 1, 0x7F, 1, 0x7F, 0x60, 3, 0x7F, 0x7F, 0x7F, 1, 0x7F];
        let funcs = vec![3, 0, 1, 0];
        let exports = vec![2, 1, b'e', 0, 0, 1, b'g', 0, 2];
        // f0: local.get 0; i32.const 5; i32.const 6; call 1; local.get 0; i32.const 7; i32.const 8; call 1; i32.add; end
        let b0 = vec![0, 0x20, 0, 0x41, 5, 0x41, 6, 0x10, 1, 0x20, 0, 0x41, 7, 0x41, 8, 0x10, 1, 0x6A, 0x0B];
        // f1: local.get 0; call 2; end
        let b1 = vec![0, 0x20, 0, 0x10, 2, 0x0B];
        // f2: local.get 0; i32.const 1; i32.add; end
        let b2 = vec![0, 0x20, 0, 0x41, 1, 0x6A, 0x0B];
        let m = module(&[(1, types), (3, funcs), (7, exports), (10, code(&[b0, b1, b2]))]);
        let s = shrink_wasm(&m).unwrap();
        check_shrunk(&m, &s).unwrap();
        assert_eq!(shrink_wasm(&s).unwrap(), s, "idempotent");
        let out = outline(&s).unwrap();
        // f1 should have its 2 trailing unused params trimmed and then fold directly into f2!
        assert_eq!(out.funcs.len(), 2, "trampoline f1 should be eliminated after trimming unused params");
        assert!(s.len() < m.len());
        if let Ok(st) = std::process::Command::new("node")
            .arg("-e")
            .arg("const b = Buffer.from(process.argv[1], 'hex'); if (!WebAssembly.validate(b)) process.exit(1); const i = new WebAssembly.Instance(new WebAssembly.Module(b)); if (i.exports.e(10) !== 22 || i.exports.g(10) !== 11) process.exit(2);")
            .arg(s.iter().map(|b| format!("{b:02x}")).collect::<String>())
            .status()
        {
            assert!(st.success(), "trimmed module failed runtime check in Node");
        }
    }

    #[test]
    fn shrink_inlines_single_caller_and_preserves_loop_zero_inits() {
        // Type 0: (i32) -> i32.
        // f0 (exported): loops `n` times calling single-caller helper f1(i), accumulating the sum.
        // f1 (unpinned): declares 1 i32 local `acc` (implicitly 0!), adds `acc + (param0 + 1)`,
        // writes `acc = 999` (to test that re-entering f1 in the loop MUST reset `acc` to 0!),
        // and returns the old `acc + param0 + 1`.
        let types = vec![1, 0x60, 1, 0x7F, 1, 0x7F];
        let funcs = vec![2, 0, 0];
        let exports = vec![1, 1, b'f', 0, 0];
        // f0: (local i32 i32) -> local 1 = sum, local 2 = i
        // loop
        //   local.get 2; call 1; local.get 1; i32.add; local.set 1
        //   local.get 2; i32.const 1; i32.add; local.tee 2; local.get 0; i32.lt_u; br_if 0
        // end; local.get 1; end
        let b0 = vec![
            1, 2, 0x7F,
            0x03, 0x40,
            0x20, 2, 0x10, 1, 0x20, 1, 0x6A, 0x21, 1,
            0x20, 2, 0x41, 1, 0x6A, 0x22, 2, 0x20, 0, 0x49, 0x0D, 0,
            0x0B,
            0x20, 1, 0x0B,
        ];
        // f1: (local i32 i32) -> local 1 = implicitly 0! local 2 = result
        // local.get 1; local.get 0; i32.add; i32.const 1; i32.add; local.set 2
        // i32.const 99; local.set 1
        // local.get 2; end
        // Note: if inlined inside f0's loop without preserving zero-init of local 1,
        // iteration 2 would read 99 instead of 0!
        let b1 = vec![
            1, 2, 0x7F,
            0x20, 1, 0x20, 0, 0x6A, 0x41, 1, 0x6A, 0x21, 2,
            0x41, 99, 0x21, 1,
            0x20, 2, 0x0B,
        ];
        let m = module(&[(1, types), (3, funcs), (7, exports), (10, code(&[b0, b1]))]);
        let s = shrink_wasm(&m).unwrap();
        check_shrunk(&m, &s).unwrap();
        assert_eq!(shrink_wasm(&s).unwrap(), s, "idempotent");
        let out = outline(&s).unwrap();
        assert_eq!(out.funcs.len(), 1, "single-caller f1 should inline into f0");
        // For n = 4: i = 0,1,2,3 -> (0+1)+(1+1)+(2+1)+(3+1) = 1+2+3+4 = 10.
        if let Ok(st) = std::process::Command::new("node")
            .arg("-e")
            .arg("const b = Buffer.from(process.argv[1], 'hex'); if (!WebAssembly.validate(b)) process.exit(1); const i = new WebAssembly.Instance(new WebAssembly.Module(b)); if (i.exports.f(4) !== 10 || i.exports.f(1) !== 1) process.exit(2);")
            .arg(s.iter().map(|b| format!("{b:02x}")).collect::<String>())
            .status()
        {
            assert!(st.success(), "inlined loop zero-init semantics failed in Node");
        }
    }

    #[test]
    fn shrink_does_not_inline_pinned_or_mutual_recursion() {
        // f0 (exported) calls f1; f1 calls f2; f2 calls f1 (mutual recursion cycle!).
        // Neither f1 nor f2 should be inlined into the other.
        let types = vec![1, 0x60, 1, 0x7F, 1, 0x7F];
        let funcs = vec![3, 0, 0, 0];
        let exports = vec![1, 1, b'f', 0, 0];
        let b0 = vec![0, 0x20, 0, 0x10, 1, 0x0B];
        // f1: if (p0 == 0) return 0; else return f2(p0 - 1)
        let b1 = vec![0, 0x20, 0, 0x45, 0x04, 0x40, 0x41, 0, 0x0F, 0x0B, 0x20, 0, 0x41, 1, 0x6B, 0x10, 2, 0x0B];
        // f2: if (p0 == 0) return 1; else return f1(p0 - 1)
        let b2 = vec![0, 0x20, 0, 0x45, 0x04, 0x40, 0x41, 1, 0x0F, 0x0B, 0x20, 0, 0x41, 1, 0x6B, 0x10, 1, 0x0B];
        let m = module(&[(1, types), (3, funcs), (7, exports), (10, code(&[b0, b1, b2]))]);
        let s = shrink_wasm(&m).unwrap();
        check_shrunk(&m, &s).unwrap();
        assert_eq!(shrink_wasm(&s).unwrap(), s, "idempotent");
        if let Ok(st) = std::process::Command::new("node")
            .arg("-e")
            .arg("const b = Buffer.from(process.argv[1], 'hex'); if (!WebAssembly.validate(b)) process.exit(1); const i = new WebAssembly.Instance(new WebAssembly.Module(b)); if (i.exports.f(4) !== 0 || i.exports.f(3) !== 1) process.exit(2);")
            .arg(s.iter().map(|b| format!("{b:02x}")).collect::<String>())
            .status()
        {
            assert!(st.success(), "mutual recursion failed in Node");
        }
    }

    fn assert_node_check(wasm: &[u8], js_check: &str) {
        let hex: String = wasm.iter().map(|b| format!("{b:02x}")).collect();
        let script = format!(
            "const b = Buffer.from(process.argv[1], 'hex'); \
             if (!WebAssembly.validate(b)) {{ console.error('WebAssembly.validate failed'); process.exit(1); }} \
             const inst = new WebAssembly.Instance(new WebAssembly.Module(b)); \
             {js_check}"
        );
        let out = std::process::Command::new("node")
            .arg("-e")
            .arg(&script)
            .arg(&hex)
            .output()
            .expect("node must be runnable");
        assert!(
            out.status.success(),
            "Node check failed (status {:?}): stdout={} stderr={}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    #[test]
    fn shrink_preserves_branches_discarding_extra_operands_poc1_poc2_poc3() {
        // PoC 1: `block (result i32) global.get 0 i32.const 42 br 0 end`
        // `br 0` discards `global.get 0` and yields `42`.
        let poc1 = module(&[
            (1, vec![1, 0x60, 0, 1, 0x7F]),
            (3, vec![1, 0]),
            (6, vec![1, 0x7F, 1, 0x41, 7, 0x0B]),
            (7, vec![1, 1, b'f', 0, 0]),
            (10, code(&[vec![0, 0x02, 0x7F, 0x23, 0, 0x41, 42, 0x0C, 0, 0x0B, 0x0B]])),
        ]);
        assert_node_check(&poc1, "if (inst.exports.f() !== 42) process.exit(2);");
        let s1 = shrink_wasm(&poc1).unwrap();
        assert_eq!(shrink_wasm(&s1).unwrap(), s1, "PoC 1 idempotent");
        assert_node_check(&s1, "if (inst.exports.f() !== 42) process.exit(2);");

        // PoC 2: `i64.const 1 block i64.const 2 br 0 end global.set 0 i32.const 7 br 0`
        // `br 0` discards `i64.const 2`, so `global.set 0` MUST store `1n` (not `2n`).
        let poc2 = module(&[
            (1, vec![1, 0x60, 0, 1, 0x7F]),
            (3, vec![1, 0]),
            (6, vec![1, 0x7E, 1, 0x42, 0, 0x0B]),
            (7, vec![2, 1, b'g', 3, 0, 1, b'f', 0, 0]),
            (
                10,
                code(&[vec![
                    0, 0x42, 1, 0x02, 0x40, 0x42, 2, 0x0C, 0, 0x0B, 0x24, 0, 0x41, 7, 0x0C, 0, 0x0B,
                ]]),
            ),
        ]);
        assert_node_check(
            &poc2,
            "if (inst.exports.f() !== 7 || inst.exports.g.value !== 1n) process.exit(2);",
        );
        let s2 = shrink_wasm(&poc2).unwrap();
        assert_eq!(shrink_wasm(&s2).unwrap(), s2, "PoC 2 idempotent");
        assert_node_check(
            &s2,
            "if (inst.exports.f() !== 7 || inst.exports.g.value !== 1n) process.exit(2);",
        );

        // PoC 3: single-caller callee whose `return` discards an extra operand on the stack.
        let poc3 = module(&[
            (1, vec![1, 0x60, 1, 0x7F, 1, 0x7F]),
            (3, vec![2, 0, 0]),
            (7, vec![1, 1, b'f', 0, 0]),
            (
                10,
                code(&[
                    vec![0, 0x20, 0, 0x10, 1, 0x41, 1, 0x6A, 0x0B],
                    vec![0, 0x20, 0, 0x20, 0, 0x41, 3, 0x6C, 0x0F, 0x0B],
                ]),
            ),
        ]);
        assert_node_check(&poc3, "if (inst.exports.f(5) !== 16) process.exit(2);");
        let s3 = shrink_wasm(&poc3).unwrap();
        assert_eq!(shrink_wasm(&s3).unwrap(), s3, "PoC 3 idempotent");
        assert_node_check(&s3, "if (inst.exports.f(5) !== 16) process.exit(2);");
    }

    #[test]
    fn shrink_preserves_existing_branch_to_if_without_debug_panic() {
        // Valid Wasm that ALREADY branches to an `if` label, plus an optimizable
        // `i32.const 10; i32.const 0; i32.add` so `optimize_body` commits a rewrite.
        let body = vec![
            1, 1, 0x7F, // 1 i32 local (idx 2)
            0x20, 0,    // local.get 0
            0x04, 0x40, // if (void)
            0x20, 1,    // local.get 1
            0x0D, 0,    // br_if 0 (targets `if`!)
            0x41, 10,   // i32.const 10
            0x41, 0,    // i32.const 0
            0x6A,       // i32.add
            0x21, 2,    // local.set 2
            0x0B,       // end
            0x20, 2,    // local.get 2
            0x0B,       // end
        ];
        let m = module(&[
            (1, vec![1, 0x60, 2, 0x7F, 0x7F, 1, 0x7F]),
            (3, vec![1, 0]),
            (7, vec![1, 1, b'f', 0, 0]),
            (10, code(&[body])),
        ]);
        let check = "if (inst.exports.f(0, 0) !== 0 || inst.exports.f(1, 1) !== 0 || inst.exports.f(1, 0) !== 10) process.exit(2);";
        assert_node_check(&m, check);
        let s = shrink_wasm(&m).unwrap();
        assert_eq!(shrink_wasm(&s).unwrap(), s, "branch-to-if idempotent");
        assert_node_check(&s, check);
    }

    #[test]
    fn shrink_preserves_br_if_br_table_nested_return_and_unreachable_excess_operands() {
        // 1. `br_if` discarding an extra stack operand when taken.
        let m_br_if = module(&[
            (1, vec![1, 0x60, 1, 0x7F, 1, 0x7F]),
            (3, vec![1, 0]),
            (6, vec![1, 0x7F, 1, 0x41, 0, 0x0B]),
            (7, vec![2, 1, b'g', 3, 0, 1, b'f', 0, 0]),
            (
                10,
                code(&[vec![
                    0, 0x41, 1, 0x02, 0x7F, 0x41, 0xE3, 0x00, 0x41, 42, 0x20, 0, 0x0D, 0, 0x1A, 0x1A, 0x41, 7, 0x0B,
                    0x24, 0, 0x0B,
                ]]),
            ),
        ]);
        let check_br_if = "if (inst.exports.f(1) !== 1 || inst.exports.g.value !== 42) process.exit(2); \
                           if (inst.exports.f(0) !== 1 || inst.exports.g.value !== 7) process.exit(3);";
        assert_node_check(&m_br_if, check_br_if);
        let s_br_if = shrink_wasm(&m_br_if).unwrap();
        assert_eq!(shrink_wasm(&s_br_if).unwrap(), s_br_if);
        assert_node_check(&s_br_if, check_br_if);

        // 2. `br_table` where one target discards an operand below an inner block.
        let m_br_table = module(&[
            (1, vec![1, 0x60, 1, 0x7F, 1, 0x7F]),
            (3, vec![1, 0]),
            (6, vec![1, 0x7F, 1, 0x41, 0, 0x0B]),
            (7, vec![2, 1, b'g', 3, 0, 1, b'f', 0, 0]),
            (
                10,
                code(&[vec![
                    0, 0x02, 0x40, 0x41, 11, 0x02, 0x40, 0x20, 0, 0x0E, 1, 0, 1, 0x0B, 0x24, 0, 0x41, 5, 0x0F, 0x0B,
                    0x41, 6, 0x0B,
                ]]),
            ),
        ]);
        let check_br_table = "if (inst.exports.f(1) !== 6 || inst.exports.g.value !== 0) process.exit(2); \
                              if (inst.exports.f(0) !== 5 || inst.exports.g.value !== 11) process.exit(3);";
        assert_node_check(&m_br_table, check_br_table);
        let s_br_table = shrink_wasm(&m_br_table).unwrap();
        assert_eq!(shrink_wasm(&s_br_table).unwrap(), s_br_table);
        assert_node_check(&s_br_table, check_br_table);

        // 3. `return` inside a nested block discarding an operand pushed before the block.
        let m_nested_ret = module(&[
            (1, vec![1, 0x60, 1, 0x7F, 1, 0x7F]),
            (3, vec![1, 0]),
            (7, vec![1, 1, b'f', 0, 0]),
            (
                10,
                code(&[vec![
                    0, 0x42, 0xFB, 0x00, 0x02, 0x40, 0x20, 0, 0x41, 10, 0x6A, 0x0F, 0x0B, 0x1A, 0x41, 0, 0x0B,
                ]]),
            ),
        ]);
        let check_nested_ret = "if (inst.exports.f(5) !== 15) process.exit(2);";
        assert_node_check(&m_nested_ret, check_nested_ret);
        let s_nested_ret = shrink_wasm(&m_nested_ret).unwrap();
        assert_eq!(shrink_wasm(&s_nested_ret).unwrap(), s_nested_ret);
        assert_node_check(&s_nested_ret, check_nested_ret);

        // 4. `unreachable` with an extra operand on the stack inside an `if`
        // (must not be corrupted by `if` tail-merging or panic-tail factoring).
        let m_unr_extra = module(&[
            (1, vec![2, 0x60, 1, 0x7F, 1, 0x7F, 0x60, 0, 0]),
            (3, vec![2, 0, 1]),
            (7, vec![2, 1, b'f', 0, 0, 1, b'p', 0, 1]),
            (
                10,
                code(&[
                    // f(x): if (x == 0) { i32.const 1; call p; unreachable }
                    //       if (x == 1) { i32.const 2; call p; unreachable }
                    //       i32.const 3; call p; unreachable
                    vec![
                        0,
                        0x20, 0, 0x45, 0x04, 0x40, 0x41, 1, 0x10, 1, 0x00, 0x0B,
                        0x20, 0, 0x41, 1, 0x46, 0x04, 0x40, 0x41, 2, 0x10, 1, 0x00, 0x0B,
                        0x41, 3, 0x10, 1, 0x00, 0x0B,
                    ],
                    // p(): nop
                    vec![0, 0x01, 0x0B],
                ]),
            ),
        ]);
        assert_node_check(&m_unr_extra, "let trapped = false; try { inst.exports.f(0); } catch { trapped = true; } if (!trapped) process.exit(2);");
        let s_unr_extra = shrink_wasm(&m_unr_extra).unwrap();
        assert_eq!(shrink_wasm(&s_unr_extra).unwrap(), s_unr_extra);
        assert_node_check(&s_unr_extra, "let trapped = false; try { inst.exports.f(0); } catch { trapped = true; } if (!trapped) process.exit(2);");
    }

    #[test]
    fn shrink_memo_preserves_multi_round_inlining_and_is_idempotent() {
        // Exported `entry(x)` calls:
        // - a 4-level single-caller chain `c0 -> c1 -> c2 -> c3` (must inline across rounds),
        // - an un-trimmable 2-param helper `keep_unused(a, unused)` called twice with non-pure
        //   second args `(x + 1)` so Pass 3b rejects it once and memoizes the rejection across rounds.
        // Types: 0 = (i32) -> i32, 1 = (i32, i32) -> i32.
        let types = vec![2, 0x60, 1, 0x7F, 1, 0x7F, 0x60, 2, 0x7F, 0x7F, 1, 0x7F];
        let funcs = vec![6, 0, 1, 0, 0, 0, 0];
        let exports = vec![1, 5, b'e', b'n', b't', b'r', b'y', 0, 0];
        let entry = vec![
            0, // 0 locals
            0x20, 0, 0x10, 2, // call c0(x)
            0x20, 0, 0x41, 1, 0x6A, // x + 1 (non-pure arg for keep_unused)
            0x10, 1, // call keep_unused(c0(x), x + 1)
            0x20, 0, 0x41, 2, 0x6A, // x + 2
            0x10, 1, // call keep_unused(prev, x + 2)
            0x0B,
        ];
        // keep_unused(a, _b) = a + 3 (2nd param unused, but callers pass non-pure args)
        let keep_unused = vec![0, 0x20, 0, 0x41, 3, 0x6A, 0x0B];
        // c0(x) = c1(x) + 1; c1(x) = c2(x) + 2; c2(x) = c3(x) + 4; c3(x) = x + 8
        let c0 = vec![0, 0x20, 0, 0x10, 3, 0x41, 1, 0x6A, 0x0B];
        let c1 = vec![0, 0x20, 0, 0x10, 4, 0x41, 2, 0x6A, 0x0B];
        let c2 = vec![0, 0x20, 0, 0x10, 5, 0x41, 4, 0x6A, 0x0B];
        let c3 = vec![0, 0x20, 0, 0x41, 8, 0x6A, 0x0B];

        let m = module(&[
            (1, types),
            (3, funcs),
            (7, exports),
            (10, code(&[entry, keep_unused, c0, c1, c2, c3])),
        ]);
        // entry(10) = (((10 + 8 + 4 + 2 + 1) + 3) + 3) = 31
        let check = "if (inst.exports.entry(10) !== 31 || inst.exports.entry(-5) !== 16) process.exit(2);";
        assert_node_check(&m, check);
        let shrunk = shrink_wasm(&m).unwrap();
        assert!(shrunk.len() < m.len());
        assert_eq!(shrink_wasm(&shrunk).unwrap(), shrunk, "shrink_wasm must remain idempotent");
        assert!(
            outline(&shrunk).unwrap().funcs.len() <= 2,
            "all 4 single-caller chain helpers should inline"
        );
        assert_node_check(&shrunk, check);
    }

    #[test]
    fn shrink_if_else_tail_merge_preserves_branch_to_if() {
        // Exact 24-byte-body PoC module: `br_if 0` inside `if` targets the `if`
        // label, so `main(1, 1, 0)` must jump to `end` and return 3 (not 7).
        let poc: Vec<u8> = vec![
            0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
            0x01, 0x08, 0x01, 0x60, 0x03, 0x7f, 0x7f, 0x7f, 0x01, 0x7f,
            0x03, 0x02, 0x01, 0x00,
            0x07, 0x08, 0x01, 0x04, 0x6d, 0x61, 0x69, 0x6e, 0x00, 0x00,
            0x0a, 0x16, 0x01, 0x14, 0x00, 0x20, 0x00, 0x04, 0x40, 0x20,
            0x01, 0x0d, 0x00, 0x41, 0x07, 0x0f, 0x05, 0x41, 0x07, 0x0f,
            0x0b, 0x41, 0x03, 0x0b,
        ];
        let check = "if (inst.exports.main(1, 1, 0) !== 3 || inst.exports.main(1, 0, 0) !== 7 || inst.exports.main(0, 1, 0) !== 7) process.exit(2);";
        assert_node_check(&poc, check);
        let shrunk = shrink_wasm(&poc).unwrap();
        assert_eq!(shrink_wasm(&shrunk).unwrap(), shrunk, "branch-to-if PoC must be idempotent");
        assert_node_check(&shrunk, check);
    }

    #[test]
    fn shrink_inline_memo_batch_after_single_rejection_is_idempotent() {
        // Reproduces B1: caller `entry` (0 locals) calls two single-caller
        // helpers `A` and `B`:
        // - Round 1: `A` is a leaf (0 locals, uses param twice -> needs 1 local
        //   when inlined alone into 0-local `entry`, so `locs_ok` rejects `A`
        //   alone into `rejected_inline`). Meanwhile `B` is NOT yet a leaf
        //   because `B` calls `C`, which inlines into `B` in Round 1.
        // - Round 2: `B` is now a leaf too (1 local, early `return` + loop
        //   zero-init makes `B` alone slightly exceed its single byte budget).
        //   Together `{A, B}` share 1 local (`1 <= 0 + 0 + 1`) and `A`'s byte
        //   savings cover `B`'s overhead so batch-inlining `{A, B}` succeeds.
        //   Pruning `A` before the batch fast path would leave `{B}` alone,
        //   reject it, and break `shrink_wasm(&out) == out`.
        //
        // Types: 0 = (i32) -> i32
        // Funcs: 0 = import env.imp (type 0)
        //        1 = entry (type 0, exported)
        //        2 = A (type 0, leaf)
        //        3 = B (type 0, calls C)
        //        4 = C (type 0, leaf)
        let types = vec![1, 0x60, 1, 0x7F, 1, 0x7F];
        let imports = vec![1, 3, b'e', b'n', b'v', 3, b'i', b'm', b'p', 0x00, 0];
        let funcs = vec![4, 0, 0, 0, 0];
        let exports = vec![1, 5, b'e', b'n', b't', b'r', b'y', 0x00, 1];
        // entry(x):
        //   A(imp(x)) + (loop { ... call B(x) ... })
        // Put `call B` inside a `loop` so `B`'s uninitialized local keeps its
        // `i32.const 0; local.set` init on inlining, pushing `B` alone over
        // its single byte budget while `{A, B}` batch still wins net bytes.
        let entry = vec![
            0, // 0 locals
            0x20, 0, 0x10, 0, 0x10, 2, // A(imp(x))
            0x03, 0x40, // loop (void)
            0x20, 0, 0x10, 3, // B(x)
            0x0D, 0, // br_if 0 (repeat while B(x) != 0)
            0x0B, // end loop
            0x0B,
        ];
        // A(a): a * a (0 locals -> needs 1 local in entry -> rejected alone by `locs_ok`).
        let a_body = vec![0, 0x20, 0, 0x20, 0, 0x6C, 0x0B];
        // B(x): 1 i32 local (loc 1, read before conditionally written -> needs zero-init in loop).
        // Calls C(x) in Round 1; if C(x) != 0, returns 99 (early return forces `block` wrapper).
        let b_body = vec![
            1, 1, 0x7F, // 1 i32 local (loc 1)
            0x20, 0, 0x10, 4, // C(x)
            0x04, 0x40, // if (void)
            0x41, 0x63, 0x0F, // i32.const -29; return
            0x0B, // end if
            0x20, 0, 0x04, 0x40, // if x != 0
            0x20, 0, 0x10, 0, 0x21, 1, // loc1 = imp(x)
            0x0B, // end if
            0x20, 1, // return loc1
            0x0B,
        ];
        // C(x): imp(x) + 1
        let c_body = vec![0, 0x20, 0, 0x10, 0, 0x41, 1, 0x6A, 0x0B];

        let m = module(&[
            (1, types),
            (2, imports),
            (3, funcs),
            (7, exports),
            (10, code(&[entry, a_body, b_body, c_body])),
        ]);
        let s1 = shrink_wasm(&m).unwrap();
        check_shrunk(&m, &s1).unwrap();
        let s2 = shrink_wasm(&s1).unwrap();
        assert_eq!(s2, s1, "shrink_wasm must be idempotent across batch-vs-single inline memoization");
        assert_eq!(
            outline(&s1).unwrap().funcs.len(),
            1,
            "only entry should remain after C inlines into B and batch {{A, B}} inlines into entry"
        );
        if let Ok(st) = std::process::Command::new("node")
            .arg("-e")
            .arg("for (const hex of process.argv.slice(1)) { const b = Buffer.from(hex, 'hex'); if (!WebAssembly.validate(b)) process.exit(1); const i = new WebAssembly.Instance(new WebAssembly.Module(b), { env: { imp: (x) => (x - 1) | 0 } }); if (i.exports.entry(0) !== 1) process.exit(2); }")
            .arg(m.iter().map(|b| format!("{b:02x}")).collect::<String>())
            .arg(s1.iter().map(|b| format!("{b:02x}")).collect::<String>())
            .status()
        {
            assert!(st.success(), "batch-inlined module semantics failed in Node");
        }
    }
}
