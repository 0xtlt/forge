//! Lossless framed storage for `forge-lto 7` wire modules. The UTF-8 header
//! and symbol names stay readable without inflating the body.

use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::{BitSet, BlockCall, DataId, FuncId, Function, InstData, Module, ModuleDecls, Symbol};

pub(crate) const LZ4_TAG: &[u8] = b"\xffLZ4";
// Bound each allocation made from disk data.
const MAX_BODY: usize = 64 << 20;
pub(crate) const MIN_BODY: usize = 16 << 10;
const CHUNKED: &[u8] = b"\xffLZB";
const RAW: &[u8] = b"\xffRAW";
const CHUNK: usize = 1 << 20;
const MAX_CHUNKED: usize = 256 << 20;

fn write_chunks(out: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    out.write_all(CHUNKED)?;
    out.write_all(&(bytes.len() as u32).to_le_bytes())?;
    let mut buffer = vec![0; lz4_flex::block::get_maximum_output_size(CHUNK)];
    for chunk in bytes.chunks(CHUNK) {
        let len = lz4_flex::block::compress_into(chunk, &mut buffer).map_err(io::Error::other)?;
        let payload = if len < chunk.len() { &buffer[..len] } else { chunk };
        out.write_all(&(payload.len() as u32).to_le_bytes())?;
        out.write_all(payload)?;
    }
    Ok(())
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid Forge IR sidecar")
}

fn read_size(input: &mut &[u8]) -> io::Result<usize> {
    let (size, rest) = input.split_first_chunk::<4>().ok_or_else(invalid)?;
    *input = rest;
    Ok(u32::from_le_bytes(*size) as usize)
}

fn read_chunks(header: &[u8], mut input: &[u8]) -> io::Result<Vec<u8>> {
    let size = read_size(&mut input)?;
    if size > MAX_CHUNKED || size > input.len().saturating_mul(255) {
        return Err(invalid());
    }
    let mut out = Vec::with_capacity(header.len().checked_add(size).ok_or_else(invalid)?);
    out.extend_from_slice(header);
    let mut remaining = size;
    while remaining > 0 {
        let chunk = remaining.min(CHUNK);
        let packed = read_size(&mut input)?;
        let (block, rest) = input.split_at_checked(packed).ok_or_else(invalid)?;
        input = rest;
        if packed == chunk {
            out.extend_from_slice(block);
        } else {
            if packed > chunk || chunk > packed.saturating_mul(255) {
                return Err(invalid());
            }
            let start = out.len();
            out.resize(start + chunk, 0);
            if lz4_flex::block::decompress_into(block, &mut out[start..]).map_err(|_| invalid())? != chunk {
                return Err(invalid());
            }
        }
        remaining -= chunk;
    }
    if !input.is_empty() {
        return Err(invalid());
    }
    Ok(out)
}

/// Compress `bytes` into `out` as `\xffLZ4<u32 le len><lz4>` when smaller than `bytes`.
/// Returns `Ok(true)` if compressed bytes were appended, or `Ok(false)` leaving `out` unchanged.
pub(crate) fn compress_lz4_into(out: &mut Vec<u8>, bytes: &[u8]) -> io::Result<bool> {
    let base = out.len();
    let max_out = lz4_flex::block::get_maximum_output_size(bytes.len());
    out.reserve(LZ4_TAG.len() + 4 + max_out);
    out.extend_from_slice(LZ4_TAG);
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    let data_start = out.len();
    out.resize(data_start + max_out, 0);
    let compressed_len = lz4_flex::block::compress_into(bytes, &mut out[data_start..]).map_err(io::Error::other)?;
    if LZ4_TAG.len() + 4 + compressed_len < bytes.len() {
        out.truncate(data_start + compressed_len);
        return Ok(true);
    }
    out.truncate(base);
    Ok(false)
}

/// Decompress a `<u32 le len><lz4>` block (after `\xffLZ4`) into `out`, bounded by `max_size`.
pub(crate) fn decompress_lz4_block_into(block: &[u8], max_size: usize, out: &mut Vec<u8>) -> io::Result<()> {
    let (size, body) = lz4_flex::block::uncompressed_size(block).map_err(|_| invalid())?;
    if size > max_size || size > body.len().saturating_mul(255) {
        return Err(invalid());
    }
    let start = out.len();
    out.resize(start.checked_add(size).ok_or_else(invalid)?, 0);
    if lz4_flex::block::decompress_into(body, &mut out[start..]).map_err(|_| invalid())? != size {
        return Err(invalid());
    }
    Ok(())
}

/// Write a binary payload prefixed with `\xffLZ4`, `\xffLZB`, or `\xffRAW`.
pub fn write_binary_body(out: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    if bytes.len() > MAX_BODY && bytes.len() <= MAX_CHUNKED {
        return write_chunks(out, bytes);
    }
    if (MIN_BODY..=MAX_BODY).contains(&bytes.len()) {
        let mut packed = Vec::new();
        if compress_lz4_into(&mut packed, bytes)? {
            return out.write_all(&packed);
        }
    }
    out.write_all(RAW)?;
    out.write_all(bytes)
}

/// Like [`write_binary_body`], compressing directly into `out`.
pub fn append_binary_body(out: &mut Vec<u8>, bytes: &[u8]) -> io::Result<()> {
    if bytes.len() > MAX_BODY && bytes.len() <= MAX_CHUNKED {
        return write_chunks(out, bytes);
    }
    if (MIN_BODY..=MAX_BODY).contains(&bytes.len()) && compress_lz4_into(out, bytes)? {
        return Ok(());
    }
    out.extend_from_slice(RAW);
    out.extend_from_slice(bytes);
    Ok(())
}

/// Decode a framed `forge-lto 7` sidecar (raw, LZ4, or chunked LZ4).
pub fn decode(data: Vec<u8>) -> io::Result<Vec<u8>> {
    decode_split(data).map(|(bytes, _)| bytes)
}

/// Like [`decode`], returning `(decoded, body_start)` after the header and name lines.
pub fn decode_split(mut data: Vec<u8>) -> io::Result<(Vec<u8>, usize)> {
    if !data.starts_with(b"forge-lto 7 ") {
        return Err(invalid());
    }
    // 0xff cannot occur in the UTF-8 header or symbol names.
    let i = data.iter().position(|&b| b == 0xff).ok_or_else(invalid)?;
    if i == 0 || data[i - 1] != b'\n' {
        return Err(invalid());
    }
    let prefix = std::str::from_utf8(&data[..i]).map_err(|_| invalid())?;
    let (header, names) = prefix.split_once('\n').ok_or_else(invalid)?;
    let mut counts = header.split_ascii_whitespace().skip(2);
    let mut count = || counts.next().and_then(|n| n.parse::<usize>().ok()).ok_or_else(invalid);
    let expected = count()?.checked_add(count()?).ok_or_else(invalid)?;
    if names.bytes().filter(|&b| b == b'\n').count() != expected {
        return Err(invalid());
    }
    if data[i..].starts_with(RAW) {
        data.drain(i..i + RAW.len());
        return Ok((data, i));
    }
    if let Some(blocks) = data[i..].strip_prefix(CHUNKED) {
        return Ok((read_chunks(&data[..i], blocks)?, i));
    }
    let block = data[i..].strip_prefix(LZ4_TAG).ok_or_else(invalid)?;
    let mut out = data[..i].to_vec();
    decompress_lz4_block_into(block, MAX_BODY, &mut out)?;
    Ok((out, i))
}

/// Index entry for one defined function in a `forge-lto 7` wire module.
#[derive(Clone, Debug)]
pub struct BinFuncEntry {
    pub id: FuncId,
    pub func_refs: Vec<FuncId>,
    pub data_refs: Vec<DataId>,
    pub offset: u32,
    pub len: u32,
}

/// Header section of a `forge-lto 7` wire module: declarations plus
/// per-function symbol references and byte ranges into the body blob.
pub struct BinIndex {
    pub decls: ModuleDecls,
    pub funcs: Vec<BinFuncEntry>,
}

fn collect_body_refs(f: &Function) -> (Vec<FuncId>, Vec<DataId>) {
    let mut func_refs = Vec::new();
    let mut data_refs = Vec::new();
    for (_, i) in f.layout_insts() {
        match *f.inst(i) {
            InstData::Call { callee, .. } => func_refs.push(callee),
            InstData::SymbolAddr { sym: Symbol::Func(id), .. } => func_refs.push(id),
            InstData::SymbolAddr { sym: Symbol::Data(id), .. } | InstData::TlsAddr { data: id } => data_refs.push(id),
            _ => {}
        }
    }
    func_refs.sort_unstable();
    func_refs.dedup();
    data_refs.sort_unstable();
    data_refs.dedup();
    (func_refs, data_refs)
}

fn body_range(entry: &BinFuncEntry) -> io::Result<std::ops::Range<usize>> {
    let start = entry.offset as usize;
    let end = start.checked_add(entry.len as usize).ok_or_else(invalid)?;
    Ok(start..end)
}

/// Bound the per-function body array allocated during module decode.
fn check_body_slots(num_funcs: usize) -> io::Result<()> {
    if num_funcs > crate::wire::MAX_DECODE_BYTES / std::mem::size_of::<Option<Function>>() {
        return Err(invalid());
    }
    Ok(())
}

/// Verify branch argument counts on laid-out blocks before any pass runs.
fn check_branch_arity(body: &Function) -> io::Result<()> {
    let check = |bc: &BlockCall| -> io::Result<()> {
        if body.list(bc.args).len() != body.blocks[bc.block.index()].params.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Forge sidecar branch argument count does not match the target block",
            ));
        }
        Ok(())
    };
    for &b in &body.layout {
        for &i in &body.blocks[b.index()].insts {
            match body.insts[i.index()] {
                InstData::Jump { dest } => check(&dest)?,
                InstData::Brif { then_dest, else_dest, .. } => {
                    check(&then_dest)?;
                    check(&else_dest)?;
                }
                InstData::Invoke { normal, unwind, .. } => {
                    check(&normal)?;
                    check(&unwind)?;
                }
                InstData::Switch { table, .. } => {
                    let switch = body.switches.get(table.index()).ok_or_else(invalid)?;
                    for (_, bc) in &switch.cases {
                        check(bc)?;
                    }
                    check(&switch.default)?;
                }
                _ => {}
            }
        }
    }
    Ok(())
}

// ---- compact fixed-width binary codec (`forge-lto 7`) ----

fn write_wire_index(out: &mut Vec<u8>, decls: &ModuleDecls, entries: &[BinFuncEntry]) {
    write_wire_index_to(
        &mut crate::wire::Writer::new(out),
        decls,
        entries.len(),
        entries.iter().map(|entry| (entry, entry.offset)),
    );
}

fn write_wire_entries_to<'a, const COUNT: bool>(
    w: &mut crate::wire::Writer<'_, COUNT>,
    count: usize,
    entries: impl Iterator<Item = (&'a BinFuncEntry, u32)>,
) {
    w.len(count);
    let mut prev_id = 0u32;
    for (entry, offset) in entries {
        w.vars32(entry.id.0.wrapping_sub(prev_id) as i32);
        prev_id = entry.id.0.wrapping_add(1);
        w.varu32(offset);
        w.varu32(entry.len);
        w.len(entry.func_refs.len());
        let mut prev_f = 0u32;
        for fr in &entry.func_refs {
            w.vars32(fr.0.wrapping_sub(prev_f) as i32);
            prev_f = fr.0.wrapping_add(1);
        }
        w.len(entry.data_refs.len());
        let mut prev_d = 0u32;
        for dr in &entry.data_refs {
            w.vars32(dr.0.wrapping_sub(prev_d) as i32);
            prev_d = dr.0.wrapping_add(1);
        }
    }
}

fn write_wire_index_to<'a, const COUNT: bool>(
    w: &mut crate::wire::Writer<'_, COUNT>,
    decls: &ModuleDecls,
    count: usize,
    entries: impl Iterator<Item = (&'a BinFuncEntry, u32)>,
) {
    crate::wire::write_module_decls(w, decls);
    write_wire_entries_to(w, count, entries);
}

fn read_wire_index(bytes: &[u8], budget: usize) -> io::Result<BinIndex> {
    let mut r = crate::wire::Reader::with_budget(bytes, budget);
    let decls = crate::wire::read_module_decls(&mut r)?;
    let (n, mut funcs) = r.vec(5)?;
    let mut prev_id = 0u32;
    for _ in 0..n {
        let id_val = prev_id.wrapping_add(r.vars32()? as u32);
        prev_id = id_val.wrapping_add(1);
        let id = FuncId(id_val);
        let offset = r.varu32()?;
        let len = r.varu32()?;
        let (nf, mut func_refs) = r.vec(1)?;
        let mut prev_f = 0u32;
        for _ in 0..nf {
            let v = prev_f.wrapping_add(r.vars32()? as u32);
            prev_f = v.wrapping_add(1);
            func_refs.push(FuncId(v));
        }
        let (nd, mut data_refs) = r.vec(1)?;
        let mut prev_d = 0u32;
        for _ in 0..nd {
            let v = prev_d.wrapping_add(r.vars32()? as u32);
            prev_d = v.wrapping_add(1);
            data_refs.push(DataId(v));
        }
        funcs.push(BinFuncEntry { id, func_refs, data_refs, offset, len });
    }
    if !r.is_empty() {
        return Err(invalid());
    }
    Ok(BinIndex { decls, funcs })
}

fn validate_wire_index(index: &BinIndex, bodies_len: usize) -> io::Result<()> {
    let decls = &index.decls;
    let func_in_bounds = |id: FuncId| id.index() < decls.funcs.len();
    let data_in_bounds = |id: DataId| id.index() < decls.datas.len();
    if crate::verify::check_decls(decls).is_err()
        || decls.personality.is_some_and(|id| !func_in_bounds(id))
        || decls.debug.as_ref().is_some_and(|d| d.funcs.iter().any(|f| !func_in_bounds(f.func)))
        || decls.datas.iter().flat_map(|d| &d.relocs).any(|r| match r.target {
            Symbol::Func(id) => !func_in_bounds(id),
            Symbol::Data(id) => !data_in_bounds(id),
        })
    {
        return Err(invalid());
    }
    let mut seen = BitSet::new(decls.funcs.len());
    let mut end = 0;
    for entry in &index.funcs {
        let range = body_range(entry)?;
        if range.start != end
            || range.is_empty()
            || range.end > bodies_len
            || !func_in_bounds(entry.id)
            || !seen.insert(entry.id.index())
            || !entry.func_refs.iter().copied().all(func_in_bounds)
            || !entry.data_refs.iter().copied().all(data_in_bounds)
            || entry.func_refs.windows(2).any(|w| w[0] >= w[1])
            || entry.data_refs.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(invalid());
        }
        end = range.end;
    }
    if end != bodies_len {
        return Err(invalid());
    }
    Ok(())
}

/// Encode `module` into the compact `forge-lto 7` payload (`[index_len][wire BinIndex][bodies]`).
pub fn encode_wire_module(module: &Module) -> io::Result<Vec<u8>> {
    let work: Vec<(FuncId, &Function)> = module.defined_funcs().collect();
    let n = work.len();
    const CHUNK_FUNCS: usize = 32;

    let encode_chunk = |chunk: &[(FuncId, &Function)]| -> io::Result<(Vec<BinFuncEntry>, Vec<u8>)> {
        let mut entries = Vec::with_capacity(chunk.len());
        let mut blob = Vec::with_capacity(chunk.len() * 192);
        for &(id, f) in chunk {
            let (func_refs, data_refs) = collect_body_refs(f);
            let start = blob.len();
            let mut w = crate::wire::Writer::new(&mut blob);
            crate::wire::write_function(&mut w, f, false);
            let len = blob.len() - start;
            let offset = u32::try_from(start).map_err(|_| io::Error::other("wire LTO bodies exceed 4 GiB"))?;
            let len = u32::try_from(len).map_err(|_| io::Error::other("wire LTO function exceeds 4 GiB"))?;
            entries.push(BinFuncEntry { id, func_refs, data_refs, offset, len });
        }
        Ok((entries, blob))
    };

    let (decls_bytes, entries, blobs, total_bodies) = if n >= 64 && crate::threads::limit() > 1 {
        let chunks: Vec<&[(FuncId, &Function)]> = work.chunks(CHUNK_FUNCS).collect();
        let num_chunks = chunks.len();
        type EncodedChunk = (Vec<BinFuncEntry>, Vec<u8>);
        let slots: Vec<std::sync::Mutex<Option<io::Result<EncodedChunk>>>> =
            (0..num_chunks).map(|_| std::sync::Mutex::new(None)).collect();
        let decls_slot: std::sync::Mutex<Option<Vec<u8>>> = std::sync::Mutex::new(None);
        // Task 0 encodes `module.decls` concurrently with the function chunks.
        let total_tasks = num_chunks + 1;
        let next = AtomicUsize::new(0);
        crate::threads::run(total_tasks, || {
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= total_tasks {
                    break;
                }
                if k == 0 {
                    let mut buf = Vec::with_capacity(module.decls.funcs.len() * 64 + module.decls.datas.len() * 64);
                    crate::wire::write_module_decls(&mut crate::wire::Writer::new(&mut buf), &module.decls);
                    *decls_slot.lock().unwrap() = Some(buf);
                } else {
                    let idx = k - 1;
                    let res = encode_chunk(chunks[idx]);
                    *slots[idx].lock().unwrap() = Some(res);
                }
            }
        });
        let decls_bytes = decls_slot.into_inner().unwrap().unwrap();
        let mut entries = Vec::with_capacity(n);
        let mut blobs = Vec::with_capacity(num_chunks);
        let mut total_bodies = 0usize;
        for slot in slots {
            let (mut chunk_entries, blob) = slot.into_inner().unwrap().unwrap()?;
            let base = u32::try_from(total_bodies).map_err(|_| io::Error::other("wire LTO bodies exceed 4 GiB"))?;
            total_bodies = total_bodies.checked_add(blob.len()).ok_or_else(|| io::Error::other("wire LTO bodies exceed 4 GiB"))?;
            if total_bodies > u32::MAX as usize {
                return Err(io::Error::other("wire LTO bodies exceed 4 GiB"));
            }
            for e in &mut chunk_entries {
                e.offset += base;
            }
            entries.extend(chunk_entries);
            blobs.push(blob);
        }
        (Some(decls_bytes), entries, blobs, total_bodies)
    } else {
        let (entries, blob) = encode_chunk(&work)?;
        let total = blob.len();
        (None, entries, vec![blob], total)
    };

    let mut out = if let Some(decls_bytes) = decls_bytes {
        let mut out = Vec::with_capacity(4 + decls_bytes.len() + entries.len() * 16 + total_bodies);
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&decls_bytes);
        write_wire_entries_to(
            &mut crate::wire::Writer::new(&mut out),
            entries.len(),
            entries.iter().map(|entry| (entry, entry.offset)),
        );
        out
    } else {
        let mut out = Vec::with_capacity(4 + module.decls.funcs.len() * 64 + total_bodies);
        out.extend_from_slice(&0u32.to_le_bytes());
        write_wire_index(&mut out, &module.decls, &entries);
        out
    };
    let index_len = out.len() - 4;
    if index_len > u32::MAX as usize {
        return Err(io::Error::other("wire LTO index exceeds 4 GiB"));
    }
    out[..4].copy_from_slice(&(index_len as u32).to_le_bytes());
    out.reserve(total_bodies);
    for blob in blobs {
        out.extend_from_slice(&blob);
    }
    Ok(out)
}

// A normal ABI parameter can take one byte on the wire and 16 in memory.
// Scale only with the checked index slice, never a claimed size or body bytes.
fn wire_index_budget(index_len: usize, base: usize) -> usize {
    let ceiling = usize::try_from(8_u64 << 30).unwrap_or(isize::MAX as usize);
    index_len.saturating_mul(16).max(base).min(ceiling)
}

/// Decode and validate a `forge-lto 7` index before any bodies are deserialized.
pub fn decode_wire_index(payload: &[u8]) -> io::Result<(BinIndex, &[u8])> {
    decode_wire_index_with_base(payload, crate::wire::MAX_DECODE_BYTES)
}

fn decode_wire_index_with_base(payload: &[u8], base: usize) -> io::Result<(BinIndex, &[u8])> {
    let (len_bytes, rest) = payload.split_first_chunk::<4>().ok_or_else(invalid)?;
    let index_len = u32::from_le_bytes(*len_bytes) as usize;
    let (index_slice, bodies) = rest.split_at_checked(index_len).ok_or_else(invalid)?;
    let index = read_wire_index(index_slice, wire_index_budget(index_slice.len(), base))?;
    validate_wire_index(&index, bodies.len())?;
    Ok((index, bodies))
}

#[derive(Default)]
struct WireDecodeScratch {
    blocks: BitSet,
    insts: BitSet,
    frefs: Vec<FuncId>,
    drefs: Vec<DataId>,
}

fn decode_wire_func(
    bodies: &[u8],
    entry: &BinFuncEntry,
    decls: &ModuleDecls,
    scratch: &mut WireDecodeScratch,
) -> io::Result<Function> {
    let slice = bodies.get(body_range(entry)?).ok_or_else(invalid)?;
    let decl = decls.funcs.get(entry.id.index()).ok_or_else(invalid)?;
    let mut r = crate::wire::Reader::new(slice);
    let (body, _) = crate::wire::read_function(&mut r, Some((decl.name.clone(), decl.sig.clone())))?;
    if body.ptr_32 != decls.ptr_32 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Forge sidecar function and module pointer widths differ"));
    }
    if !r.is_empty() || body.layout.is_empty() || body.insts.len() != body.results.len() {
        return Err(invalid());
    }
    crate::verify::check_indices(&body, Some(decls)).map_err(|_| invalid())?;
    check_branch_arity(&body)?;
    scratch.blocks.reset(body.blocks.len());
    scratch.insts.reset(body.insts.len());
    scratch.frefs.clear();
    scratch.drefs.clear();
    for block in &body.layout {
        let data = body.blocks.get(block.index()).ok_or_else(invalid)?;
        if !scratch.blocks.insert(block.index()) {
            return Err(invalid());
        }
        for inst in &data.insts {
            let idx = inst.index();
            if idx >= body.insts.len() || !scratch.insts.insert(idx) {
                return Err(invalid());
            }
            match body.insts[idx] {
                InstData::Call { callee, .. } => scratch.frefs.push(callee),
                InstData::SymbolAddr { sym: Symbol::Func(id), .. } => scratch.frefs.push(id),
                InstData::SymbolAddr { sym: Symbol::Data(id), .. } | InstData::TlsAddr { data: id } => {
                    scratch.drefs.push(id);
                }
                _ => {}
            }
        }
    }
    scratch.frefs.sort_unstable();
    scratch.frefs.dedup();
    scratch.drefs.sort_unstable();
    scratch.drefs.dedup();
    // A forged summary can otherwise hide references during dependency pruning.
    if scratch.frefs != entry.func_refs || scratch.drefs != entry.data_refs {
        return Err(invalid());
    }
    Ok(body)
}

/// Build a pruned `forge-lto 7` payload containing only entries where `keep[i]` is true.
pub fn encode_pruned_wire(
    decls: &ModuleDecls,
    funcs: &[BinFuncEntry],
    bodies: &[u8],
    keep: &[bool],
    max_bytes: usize,
) -> io::Result<Vec<u8>> {
    if funcs.len() != keep.len() {
        return Err(invalid());
    }
    let kept = funcs.iter().zip(keep).filter_map(|(entry, &live)| live.then_some(entry));
    let mut total_bodies = 0u32;
    let mut count = 0;
    for entry in kept.clone() {
        total_bodies = total_bodies.checked_add(entry.len).ok_or_else(invalid)?;
        if total_bodies as usize > max_bytes || body_range(entry)?.end > bodies.len() {
            return Err(invalid());
        }
        count += 1;
    }
    let entries = kept.clone().scan(0u32, |offset, entry| {
        let start = *offset;
        *offset += entry.len;
        Some((entry, start))
    });
    let mut unused = Vec::new();
    let mut counter = crate::wire::Writer::counting(&mut unused);
    write_wire_index_to(&mut counter, decls, count, entries.clone());
    let index_len = u32::try_from(counter.encoded_len()).map_err(|_| invalid())?;
    let total = 4usize.checked_add(index_len as usize)
        .and_then(|n| n.checked_add(total_bodies as usize))
        .filter(|&n| n <= max_bytes)
        .ok_or_else(invalid)?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&index_len.to_le_bytes());
    write_wire_index_to(&mut crate::wire::Writer::new(&mut out), decls, count, entries);
    for entry in kept {
        out.extend_from_slice(&bodies[body_range(entry)?]);
    }
    Ok(out)
}

/// Reconstruct a full [`Module`] from a `forge-lto 7` payload.
pub fn decode_wire_module(payload: &[u8]) -> io::Result<Module> {
    let (index, bodies) = decode_wire_index(payload)?;
    decode_wire_indexed_module(index, bodies, None, true)
}

/// Reconstruct a module from its validated `forge-lto 7` index, optionally
/// skipping dead bodies and optionally skipping symbol-name index rebuilds
/// (e.g. when the module is passed straight into [`crate::merge_modules`]).
pub fn decode_wire_indexed_module(
    mut index: BinIndex,
    bodies: &[u8],
    keep: Option<&[bool]>,
    rebuild_indices: bool,
) -> io::Result<Module> {
    if keep.is_some_and(|keep| keep.len() != index.funcs.len()) {
        return Err(invalid());
    }
    let num_funcs = index.decls.funcs.len();
    check_body_slots(num_funcs)?;
    if rebuild_indices {
        index.decls.rebuild_indices();
    }
    let mut module_bodies: Vec<Option<Function>> = vec![None; num_funcs];
    let live: Vec<usize> = match keep {
        Some(keep) => (0..index.funcs.len()).filter(|&i| keep[i]).collect(),
        None => (0..index.funcs.len()).collect(),
    };
    if live.len() >= 64 && crate::threads::limit() > 1 {
        const CHUNK_FUNCS: usize = 32;
        let chunks: Vec<&[usize]> = live.chunks(CHUNK_FUNCS).collect();
        let num_chunks = chunks.len();
        type DecodedChunk = Vec<(FuncId, Function)>;
        let slots: Vec<std::sync::Mutex<Option<io::Result<DecodedChunk>>>> =
            (0..num_chunks).map(|_| std::sync::Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        let decls = &index.decls;
        let entries = &index.funcs;
        crate::threads::run(num_chunks, || {
            let mut scratch = WireDecodeScratch::default();
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= num_chunks {
                    break;
                }
                let chunk = chunks[k];
                let mut decoded = Vec::with_capacity(chunk.len());
                let mut err = None;
                for &i in chunk {
                    let entry = &entries[i];
                    match decode_wire_func(bodies, entry, decls, &mut scratch) {
                        Ok(body) => decoded.push((entry.id, body)),
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                *slots[k].lock().unwrap() = Some(match err {
                    Some(e) => Err(e),
                    None => Ok(decoded),
                });
            }
        });
        for slot in slots {
            for (id, body) in slot.into_inner().unwrap().unwrap()? {
                let slot = module_bodies.get_mut(id.index()).ok_or_else(invalid)?;
                *slot = Some(body);
            }
        }
    } else {
        let mut scratch = WireDecodeScratch::default();
        for i in live {
            let entry = &index.funcs[i];
            let slot = module_bodies.get_mut(entry.id.index()).ok_or_else(invalid)?;
            *slot = Some(decode_wire_func(bodies, entry, &index.decls, &mut scratch)?);
        }
    }
    Ok(Module { decls: index.decls, bodies: module_bodies })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ValueDef, ValueList};

    fn decode_one(body: &Function, id: FuncId, decls: &ModuleDecls) -> io::Result<Function> {
        let mut bytes = Vec::new();
        crate::wire::write_function(&mut crate::wire::Writer::new(&mut bytes), body, false);
        let entry = BinFuncEntry { id, offset: 0, len: bytes.len() as u32, func_refs: Vec::new(), data_refs: Vec::new() };
        decode_wire_func(&bytes, &entry, decls, &mut WireDecodeScratch::default())
    }

    #[test]
    fn framing_chunked_lz4_raw_and_rejection() {
        let header = b"forge-lto 7 0 0 2\n";
        let mut encoded = header.to_vec();
        let mut body = vec![b'x'; CHUNK];
        body.extend_from_slice(b"1234567");
        write_chunks(&mut encoded, &body).unwrap();
        let (restored, start) = decode_split(encoded.clone()).unwrap();
        assert_eq!((&restored[..start], &restored[start..]), (&header[..], &body[..]));
        for end in [header.len() + 3, header.len() + 7, encoded.len() - 1] {
            assert!(decode(encoded[..end].to_vec()).is_err());
        }
        encoded.push(0);
        assert!(decode(encoded).is_err());

        for payload in [b"small".to_vec(), b"func @f\n".repeat(8192)] {
            let mut framed = b"forge-lto 7 1 0 2\nname\n".to_vec();
            let mut expected = framed.clone();
            expected.extend_from_slice(&payload);
            write_binary_body(&mut framed, &payload).unwrap();
            if payload.len() >= MIN_BODY {
                assert!(framed.len() < expected.len() / 2);
                assert!(decode(framed[..framed.len() / 2].to_vec()).is_err());
            }
            assert_eq!(decode(framed).unwrap(), expected);
        }

        for bad in [
            b"forge-lto 2 0 0 2\nfunc @f() {}\n".as_slice(),
            b"forge-lto 3 0 0 1\n\xffRAWx",
            b"forge-lto 7 0 0 1\nno_marker",
            b"forge-lto 7 0 0 1\nextra\n\xffRAWx",
            b"forge-lto 7 0 0 0\n\xffLZ4\xff\xff\xff\xffx",
            b"forge-lto 7 0 0 0\n\xffLZB\xff\xff\xff\xff",
        ] {
            assert!(decode_split(bad.to_vec()).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn wire_sidecar_roundtrips_prunes_and_rejects_corruption() {
        let src = concat!(
            "data @msg local rodata align 1 = \"hi\"\n",
            "func @live(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = symbol_addr @msg\n  v2 = load.i8 v1\n  v3 = uext.i64 v2\n  v4 = iadd v0, v3\n  return v4\n}\n",
            "func @dead() -> i64 local {\nblock0:\n  v0 = iconst.i64 99\n  return v0\n}\n",
        );
        let m = crate::parse::parse_module(src).unwrap();
        let payload = encode_wire_module(&m).unwrap();
        let mut framed = b"forge-lto 7 0 0 2\n".to_vec();
        append_binary_body(&mut framed, &payload).unwrap();
        let (decoded, body_start) = decode_split(framed).unwrap();
        assert_eq!(&decoded[..body_start], b"forge-lto 7 0 0 2\n");
        assert_eq!(decode_wire_module(&decoded[body_start..]).unwrap().to_string(), m.to_string());

        let (index, bodies) = decode_wire_index(&decoded[body_start..]).unwrap();
        let pruned_payload = encode_pruned_wire(&index.decls, &index.funcs, bodies, &[true, false], usize::MAX).unwrap();
        assert!(encode_pruned_wire(&index.decls, &index.funcs, bodies, &[true, false], pruned_payload.len() - 1).is_err());
        let pruned = decode_wire_module(&pruned_payload).unwrap();
        assert!(pruned.body(pruned.decls.func_by_name("live").unwrap()).is_some());
        assert!(pruned.body(pruned.decls.func_by_name("dead").unwrap()).is_none());

        let corrupt = |edit: fn(&mut [BinFuncEntry])| {
            let mut funcs = index.funcs.clone();
            edit(&mut funcs);
            let mut bytes = vec![0; 4];
            write_wire_index(&mut bytes, &index.decls, &funcs);
            let len = (bytes.len() - 4) as u32;
            bytes[..4].copy_from_slice(&len.to_le_bytes());
            bytes.extend_from_slice(bodies);
            bytes
        };
        assert!(decode_wire_index(&corrupt(|f| f[1].id = f[0].id)).is_err());
        assert!(decode_wire_index(&corrupt(|f| f[0].data_refs.push(DataId::new(0)))).is_err());
        assert!(decode_wire_module(&corrupt(|f| f[0].data_refs.clear())).is_err());
    }

    #[test]
    fn wire_index_budgets_and_slot_bounds() {
        let mut module = Module::new();
        module.declare_func("imported_function", crate::Signature::default(), crate::Linkage::Import);
        let payload = encode_wire_module(&module).unwrap();
        let base = std::mem::size_of::<crate::FuncDecl>();
        assert!(read_wire_index(&payload[4..], base).is_err());
        let (index, bodies) = decode_wire_index_with_base(&payload, base).unwrap();
        assert_eq!(index.decls.funcs[0].name, "imported_function");
        assert!(bodies.is_empty());

        let max_base = crate::wire::MAX_DECODE_BYTES;
        assert_eq!(wire_index_budget(1, max_base), max_base);
        assert!(wire_index_budget(434_979_350, max_base) > max_base);
        assert_eq!(wire_index_budget(usize::MAX, max_base) as u64, (8_u64 << 30).min(isize::MAX as u64));

        let limit = crate::wire::MAX_DECODE_BYTES / std::mem::size_of::<Option<Function>>();
        assert!(check_body_slots(limit).is_ok() && check_body_slots(limit + 1).is_err());

        let mut bad_len = 5_u32.to_le_bytes().to_vec();
        crate::wire::Writer::new(&mut bad_len).varu32(1_000_000);
        assert!(decode_wire_index(&bad_len).is_err());
        assert!(decode_wire_index(&u32::MAX.to_le_bytes()).is_err());
    }

    #[test]
    fn wire_sidecar_locs_opt_size_and_validation() {
        let (a, b) = (crate::pack_loc(1, 7, 5), crate::pack_loc(70_000, 1 << 20, 4000));
        let src = "debug \"forge\" \"unit\" \"/src\"\ndfile \"lib.rs\"\ndfile \"other.rs\"\ndfunc @f \"m::f\" 1 6\n\n\
             func @f(i64) -> i64 export {\n  opt_cap 2\n  opt_size z\nblock0(v0: i64):\n  v1 = iconst.i64 1\n  loc 1 7 5\n  v2 = iadd v0, v1\n  loc 70000 1048576 4000\n  v3 = imul v2, v0\n  loc 0\n  return v3\n}\n";
        let m = crate::parse::parse_module(src).unwrap();
        let full = decode_wire_module(&encode_wire_module(&m).unwrap()).unwrap();
        let f = full.body(full.decls.func_by_name("f").unwrap()).unwrap();
        assert_eq!((f.locs.as_slice(), f.opt_cap, f.opt_size), (&[0, a, b][..], 2, crate::OptSize::MinSize));
        assert_eq!(full.to_string(), m.to_string());

        let id = m.decls.func_by_name("f").unwrap();
        let mut raw = Vec::new();
        crate::wire::write_function(&mut crate::wire::Writer::new(&mut raw), m.body(id).unwrap(), false);
        let entry = |bs: &[u8]| BinFuncEntry { id, offset: 0, len: bs.len() as u32, func_refs: Vec::new(), data_refs: Vec::new() };
        for bad_opt in [0x04u8, 0x30, 0x40, 0x80] {
            let mut bad = raw.clone();
            bad[1] = bad_opt;
            assert!(decode_wire_func(&bad, &entry(&bad), &m.decls, &mut WireDecodeScratch::default()).is_err());
        }
        let mut unflagged = raw;
        unflagged[0] &= !crate::wire::LOCS_COLUMNS;
        assert!(decode_wire_func(&unflagged, &entry(&unflagged), &m.decls, &mut WireDecodeScratch::default()).is_err());
    }

    #[test]
    fn wire_sidecar_rejects_bad_indices_aliases_and_branch_arity() {
        let m = crate::parse::parse_module(
            "func @f(i64) -> i64 export {\nblock0(v0: i64):\n  v1 = iconst.i64 1\n  jump block1(v1)\nblock1(v2: i64):\n  return v2\n}\n",
        ).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let valid = m.body(id).unwrap();
        assert!(decode_one(valid, id, &m.decls).is_ok());

        let mut bad = valid.clone();
        bad.results[0].first = u32::MAX;
        assert!(decode_one(&bad, id, &m.decls).is_err());

        let mut bad = valid.clone();
        bad.pool[0] = crate::Value(valid.values.len() as u32);
        assert!(decode_one(&bad, id, &m.decls).is_err());

        let mut bad = valid.clone();
        bad.values[0].def = ValueDef::Alias(crate::Value(1));
        bad.values[1].def = ValueDef::Alias(crate::Value(0));
        assert!(decode_one(&bad, id, &m.decls).is_err());

        let mut bad = valid.clone();
        bad.switches.push(crate::SwitchData {
            cases: Vec::new(),
            default: crate::BlockCall { block: valid.layout[0], args: ValueList { start: u32::MAX, len: 1 } },
        });
        assert!(decode_one(&bad, id, &m.decls).is_err());

        for short in [true, false] {
            let mut bad = valid.clone();
            let jump = bad.blocks[0].insts[1];
            let target = bad.layout[1];
            let v = bad.block_params(bad.layout[0])[0];
            let args = if short { ValueList::EMPTY } else { bad.make_list(&[v, v]) };
            bad.insts[jump.index()] = InstData::Jump { dest: BlockCall { block: target, args } };
            assert!(decode_one(&bad, id, &m.decls).is_err());
        }
    }

    #[test]
    fn wire_sidecar_parallel_roundtrip() {
        let mut m = Module::new();
        let mut ssa = crate::builder::SsaState::default();
        for i in 0..160usize {
            let name = format!("f{i}");
            let sig = crate::Signature::new(&[], &[crate::Type::I64]);
            let id = m.declare_func(&name, sig.clone(), crate::Linkage::Export);
            let mut f = Function::new(name, sig);
            let mut b = crate::builder::FunctionBuilder::new(&mut f, &mut ssa);
            let b0 = b.create_block();
            b.switch_to_block(b0);
            let v = b.iconst(crate::Type::I64, i as i64);
            b.ret(&[v]);
            b.seal_all_blocks();
            b.finalize();
            m.define_func(id, f);
        }
        let round = decode_wire_module(&encode_wire_module(&m).unwrap()).unwrap();
        assert_eq!(round.to_string(), m.to_string());
    }
}
