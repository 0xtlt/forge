//! Lossless storage for whole-program IR bodies (both legacy text and
//! binary `forge-lto 3`). The header and symbol names stay readable without
//! inflating the body (including on cache hits).

use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering};

use bincode::Options;

use crate::{DataId, FuncId, Function, InstData, Module, ModuleDecls, Symbol};

const TAG: &[u8] = b"\xffLZ4";
// LZ4 blocks have an external size. Bound each allocation made from disk
// data. Larger modules can always use the original text representation.
const MAX_BODY: usize = 64 << 20;
const MIN_BODY: usize = 16 << 10;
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
    io::Error::new(io::ErrorKind::InvalidData, "invalid compressed Forge IR")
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
    let mut text = Vec::with_capacity(header.len().checked_add(size).ok_or_else(invalid)?);
    text.extend_from_slice(header);
    let mut remaining = size;
    while remaining > 0 {
        let chunk = remaining.min(CHUNK);
        let packed = read_size(&mut input)?;
        let (block, rest) = input.split_at_checked(packed).ok_or_else(invalid)?;
        input = rest;
        if packed == chunk {
            text.extend_from_slice(block);
        } else {
            if packed > chunk || chunk > packed.saturating_mul(255) {
                return Err(invalid());
            }
            let start = text.len();
            text.resize(start + chunk, 0);
            if lz4_flex::block::decompress_into(block, &mut text[start..]).map_err(|_| invalid())? != chunk {
                return Err(invalid());
            }
        }
        remaining -= chunk;
    }
    if !input.is_empty() {
        return Err(invalid());
    }
    Ok(text)
}

pub fn write_body(out: &mut impl Write, text: &str) -> io::Result<()> {
    write_raw_body(out, text.as_bytes(), false)
}

/// Write a binary payload, always prefixed with a `0xff` marker (`\xffLZ4`,
/// `\xffLZB`, or `\xffRAW`) so `decode` locates the exact boundary after the
/// UTF-8 header and name lines even if the payload contains `0xff` bytes.
pub fn write_binary_body(out: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    write_raw_body(out, bytes, true)
}

fn write_raw_body(out: &mut impl Write, bytes: &[u8], tag_raw: bool) -> io::Result<()> {
    if bytes.len() > MAX_BODY && bytes.len() <= MAX_CHUNKED {
        return write_chunks(out, bytes);
    }
    if (MIN_BODY..=MAX_BODY).contains(&bytes.len()) {
        let block = lz4_flex::block::compress_prepend_size(bytes);
        if block.len() + TAG.len() < bytes.len() {
            out.write_all(TAG)?;
            return out.write_all(&block);
        }
    }
    if tag_raw {
        out.write_all(RAW)?;
    }
    out.write_all(bytes)
}

/// Return the original header, names and IR for raw text, raw binary, and
/// either LZ4 encoding.
pub fn decode(data: Vec<u8>) -> io::Result<Vec<u8>> {
    decode_split(data).map(|(bytes, _)| bytes)
}

/// Like [`decode`], also returning the byte offset where the decoded body
/// begins (immediately after the header and symbol name lines).
pub fn decode_split(data: Vec<u8>) -> io::Result<(Vec<u8>, usize)> {
    // 0xff cannot occur in the UTF-8 header or symbol names.
    let Some(i) = data.iter().position(|&b| b == 0xff) else { return Ok((data, 0)) };
    if i == 0 || data[i - 1] != b'\n' {
        return Err(invalid());
    }
    if let Some(raw) = data[i..].strip_prefix(RAW) {
        let mut out = Vec::with_capacity(i + raw.len());
        out.extend_from_slice(&data[..i]);
        out.extend_from_slice(raw);
        return Ok((out, i));
    }
    if let Some(blocks) = data[i..].strip_prefix(CHUNKED) {
        return Ok((read_chunks(&data[..i], blocks)?, i));
    }
    let block = data[i..].strip_prefix(TAG).ok_or_else(invalid)?;
    let (size, body) = lz4_flex::block::uncompressed_size(block).map_err(|_| invalid())?;
    if size > MAX_BODY || size > body.len().saturating_mul(255) {
        return Err(invalid());
    }
    let mut text = data[..i].to_vec();
    text.resize(i.checked_add(size).ok_or_else(invalid)?, 0);
    let written = lz4_flex::block::decompress_into(body, &mut text[i..]).map_err(|_| invalid())?;
    if written != size {
        return Err(invalid());
    }
    Ok((text, i))
}

/// Index entry for one defined function in a binary `forge-lto 3` module.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug)]
pub struct BinFuncEntry {
    pub id: FuncId,
    pub func_refs: Vec<FuncId>,
    pub data_refs: Vec<DataId>,
    pub offset: u32,
    pub len: u32,
}

/// Header section of a binary `forge-lto 3` module: declarations plus
/// per-function symbol references and byte ranges into the body blob.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct BinIndex {
    pub decls: ModuleDecls,
    pub funcs: Vec<BinFuncEntry>,
}

#[derive(serde::Serialize)]
struct BinIndexRef<'a> {
    decls: &'a ModuleDecls,
    funcs: &'a [BinFuncEntry],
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

/// Encode `module` into the binary `forge-lto 3` payload (`[index_len][BinIndex][bodies]`).
pub fn encode_binary_module(module: &Module) -> io::Result<Vec<u8>> {
    let work: Vec<(FuncId, &Function)> = module.defined_funcs().collect();
    let n = work.len();
    let encode_one = |f: &Function| -> io::Result<(Vec<FuncId>, Vec<DataId>, Vec<u8>)> {
        let (frefs, drefs) = collect_body_refs(f);
        let bytes = bincode::DefaultOptions::new().serialize(f).map_err(io::Error::other)?;
        Ok((frefs, drefs, bytes))
    };
    let encoded: Vec<(Vec<FuncId>, Vec<DataId>, Vec<u8>)> = if n >= 128 && crate::threads::limit() > 1 {
        let slots: Vec<std::sync::Mutex<Option<io::Result<(Vec<FuncId>, Vec<DataId>, Vec<u8>)>>>> =
            (0..n).map(|_| std::sync::Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        crate::threads::run(n / 32 + 1, || {
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                if k >= n {
                    break;
                }
                let res = encode_one(work[k].1);
                *slots[k].lock().unwrap() = Some(res);
            }
        });
        slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect::<io::Result<Vec<_>>>()?
    } else {
        work.iter().map(|(_, f)| encode_one(f)).collect::<io::Result<Vec<_>>>()?
    };

    let total_bodies: usize = encoded.iter().map(|(_, _, b)| b.len()).sum();
    if total_bodies > u32::MAX as usize {
        return Err(io::Error::other("binary LTO bodies exceed 4 GiB"));
    }
    let mut entries = Vec::with_capacity(n);
    let mut offset = 0u32;
    for ((id, _), (func_refs, data_refs, bytes)) in work.into_iter().zip(&encoded) {
        let len = bytes.len() as u32;
        entries.push(BinFuncEntry { id, func_refs: func_refs.clone(), data_refs: data_refs.clone(), offset, len });
        offset += len;
    }
    let index_bytes = bincode::DefaultOptions::new()
        .serialize(&BinIndexRef { decls: &module.decls, funcs: &entries })
        .map_err(io::Error::other)?;
    if index_bytes.len() > u32::MAX as usize {
        return Err(io::Error::other("binary LTO index exceeds 4 GiB"));
    }
    let mut out = Vec::with_capacity(4 + index_bytes.len() + total_bodies);
    out.extend_from_slice(&(index_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&index_bytes);
    for (_, _, bytes) in encoded {
        out.extend_from_slice(&bytes);
    }
    Ok(out)
}

/// Decode the [`BinIndex`] and raw body blob slice from a `forge-lto 3` payload.
pub fn decode_binary_index(payload: &[u8]) -> io::Result<(BinIndex, &[u8])> {
    let (len_bytes, rest) = payload.split_first_chunk::<4>().ok_or_else(invalid)?;
    let index_len = u32::from_le_bytes(*len_bytes) as usize;
    let (index_slice, bodies) = rest.split_at_checked(index_len).ok_or_else(invalid)?;
    let index: BinIndex = bincode::DefaultOptions::new()
        .with_limit(MAX_CHUNKED as u64)
        .deserialize(index_slice)
        .map_err(|_| invalid())?;
    Ok((index, bodies))
}

/// Deserialize a single [`Function`] body from the `bodies` slice of a `forge-lto 3` payload.
pub fn decode_binary_func(bodies: &[u8], entry: &BinFuncEntry) -> io::Result<Function> {
    let start = entry.offset as usize;
    let end = start.checked_add(entry.len as usize).ok_or_else(invalid)?;
    let slice = bodies.get(start..end).ok_or_else(invalid)?;
    bincode::DefaultOptions::new()
        .with_limit(MAX_CHUNKED as u64)
        .deserialize(slice)
        .map_err(|_| invalid())
}

/// Build a pruned `forge-lto 3` payload containing only entries where `keep[i]` is true.
pub fn encode_pruned_binary(decls: &ModuleDecls, funcs: &[BinFuncEntry], bodies: &[u8], keep: &[bool]) -> io::Result<Vec<u8>> {
    let mut kept_entries = Vec::new();
    let mut total_bodies = 0usize;
    for (entry, &live) in funcs.iter().zip(keep) {
        if live {
            let start = entry.offset as usize;
            let end = start.checked_add(entry.len as usize).ok_or_else(invalid)?;
            if end > bodies.len() {
                return Err(invalid());
            }
            let mut e = entry.clone();
            e.offset = total_bodies as u32;
            total_bodies += entry.len as usize;
            kept_entries.push((e, start..end));
        }
    }
    let entries: Vec<BinFuncEntry> = kept_entries.iter().map(|(e, _)| e.clone()).collect();
    let index_bytes = bincode::DefaultOptions::new()
        .serialize(&BinIndexRef { decls, funcs: &entries })
        .map_err(io::Error::other)?;
    let mut out = Vec::with_capacity(4 + index_bytes.len() + total_bodies);
    out.extend_from_slice(&(index_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&index_bytes);
    for (_, range) in kept_entries {
        out.extend_from_slice(&bodies[range]);
    }
    Ok(out)
}

/// Reconstruct a full [`Module`] from a `forge-lto 3` payload (all bodies).
pub fn decode_binary_module(payload: &[u8]) -> io::Result<Module> {
    let (mut index, bodies) = decode_binary_index(payload)?;
    index.decls.rebuild_indices();
    let mut module_bodies: Vec<Option<Function>> = vec![None; index.decls.funcs.len()];
    for entry in &index.funcs {
        let idx = entry.id.index();
        if idx >= module_bodies.len() {
            return Err(invalid());
        }
        module_bodies[idx] = Some(decode_binary_func(bodies, entry)?);
    }
    Ok(Module { decls: index.decls, bodies: module_bodies })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_bodies_restore_every_byte_and_require_a_complete_stream() {
        let header = b"forge-lto 2 0 0 2\n";
        let mut encoded = header.to_vec();
        // A compressed full chunk and a literal final chunk.
        let mut body = vec![b'x'; CHUNK];
        body.extend_from_slice(b"1234567");
        write_chunks(&mut encoded, &body).unwrap();
        let restored = decode(encoded.clone()).unwrap();
        assert_eq!(&restored[..header.len()], header);
        assert_eq!(&restored[header.len()..], &body);
        for end in [header.len() + 3, header.len() + 7, encoded.len() - 1] {
            assert!(decode(encoded[..end].to_vec()).is_err());
        }
        encoded.push(0);
        assert!(decode(encoded).is_err());
        assert!(decode(b"head\n\xffLZB\xff\xff\xff\xff".to_vec()).is_err());
    }

    #[test]
    fn both_encodings_restore_identical_text() {
        for text in ["func @f".into(), "func @f\n".repeat(8192)] {
            let mut bytes = b"forge-lto 2 1 0 2\nname\n".to_vec();
            let mut expected = bytes.clone();
            expected.extend(text.as_bytes());
            write_body(&mut bytes, &text).unwrap();
            if text.len() >= MIN_BODY {
                assert!(bytes.len() < expected.len() / 2);
                assert!(decode(bytes[..bytes.len() / 2].to_vec()).is_err());
            }
            assert_eq!(decode(bytes).unwrap(), expected);
        }
        assert!(decode(b"header\n\xffLZ4\xff\xff\xff\xffx".to_vec()).is_err());
    }

    #[test]
    fn binary_sidecar_roundtrips_and_prunes_without_parsing_dead_bodies() {
        let src = r#"
data @msg local rodata align 1 = "hi"
func @live(i64) -> i64 export {
block0(v0: i64):
  v1 = symbol_addr @msg
  v2 = load.i8 v1
  v3 = uext.i64 v2
  v4 = iadd v0, v3
  return v4
}
func @dead() -> i64 local {
block0:
  v0 = iconst.i64 99
  return v0
}
"#;
        let m = crate::parse::parse_module(src).unwrap();
        let payload = encode_binary_module(&m).unwrap();
        let mut framed = b"forge-lto 3 0 0 2\n".to_vec();
        write_binary_body(&mut framed, &payload).unwrap();
        let (decoded, body_start) = decode_split(framed).unwrap();
        assert_eq!(&decoded[..body_start], b"forge-lto 3 0 0 2\n");
        let full = decode_binary_module(&decoded[body_start..]).unwrap();
        assert_eq!(full.to_string(), m.to_string());

        let (index, bodies) = decode_binary_index(&decoded[body_start..]).unwrap();
        assert_eq!(index.funcs.len(), 2);
        let pruned_payload = encode_pruned_binary(&index.decls, &index.funcs, bodies, &[true, false]).unwrap();
        let pruned = decode_binary_module(&pruned_payload).unwrap();
        assert!(pruned.body(pruned.decls.func_by_name("live").unwrap()).is_some());
        assert!(pruned.body(pruned.decls.func_by_name("dead").unwrap()).is_none());
    }
}
