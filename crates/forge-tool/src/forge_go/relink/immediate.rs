//! A changed literal is often one MOVZ or MOVK in the entry point. Go's internal
//! linker copies that word verbatim. Exclude only the immediate bits of
//! non-relocated words from the layout key. Everything else, including
//! debug info, symbol attributes, relocations and other functions, must
//! still match. This does not apply to arbitrary ARM instructions or data.

use super::goobj::{Object, protected};
use super::{Sha256, le};
use crate::arm64_link::Immediates;
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};

const MAGIC: &[u8] = b"\"\nmain\n\n\n!\n\0go120ld";

/// Go 1.27 cmd/internal/goobj/objfile.go. Only consider the ordinary,
/// non-duplicate ABIInternal STEXT definition of main.main. The Go object
/// is at a fixed offset after the archive's second verified header.
fn function(obj: &[u8]) -> Option<(usize, usize, &[[u8; 23]])> {
    let obj = Object::parse(obj)?;
    let mut found = None;
    for (index, sym) in obj.section(3).as_chunks::<21>().0.iter().enumerate() {
        if le(sym, 0)? != 9 || &obj.data[obj.name(sym)?] != b"main.main" {
            continue;
        }
        // ABIInternal, STEXT, no flags, SymFlagLinkname.
        if found.is_some() || sym[8..13] != [1, 0, 1, 0, 16] {
            return None;
        }
        let code = obj.payload(index)?;
        if code.len() != le(sym, 13)? || !code.len().is_multiple_of(4) || code.len() > 64 << 10 {
            return None;
        }
        found = Some((code.start, code.len(), obj.relocs(index)?));
    }
    found
}

pub(super) fn verified(bytes: &[u8], ids: [usize; 2], id: &str) -> Option<std::ops::Range<usize>> {
    // Check the main content ID before allowing it to vary. cmd/go
    // hashes the archive with both complete build IDs replaced by zero.
    if bytes.len() > 1 << 20 {
        return None;
    }
    let mut h = Sha256::new();
    let mut from = 0;
    for at in ids {
        h.update(bytes.get(from..at)?);
        h.update(&[0; 41]);
        from = at + 41;
    }
    h.update(bytes.get(from..)?);
    if URL_SAFE_NO_PAD.encode(&h.finish()[..15]) != id[42..62] {
        return None;
    }
    bytes.get(from..)?.strip_prefix(MAGIC)?;
    let base = from + MAGIC.len() - 8;
    let obj = bytes.get(base..)?;
    let end = le(obj, 20 + 18 * 4)?;
    if !matches!(obj.get(end..)?, [] | [0]) {
        return None;
    }
    Some(base..base + end)
}

pub(super) fn take(bytes: &mut [u8], ids: [usize; 2], id: &str) -> Option<Immediates> {
    let body = verified(bytes, ids, id)?;
    let (start, size, relocs) = function(&bytes[body.clone()])?;
    let protected = protected(size, relocs)?;
    let base = body.start + start;
    let words = Immediates::mask_with_movk(&mut bytes[base..base + size], &protected)?;
    for at in ids {
        bytes[at..at + 41].fill(0);
    }
    Some(words)
}

#[test]
fn reject_a_truncated_symbol_table_or_a_false_entry_point() {
    // All block offsets are relative to the object, including its magic.
    let mut obj = vec![0u8; 148];
    obj[..8].copy_from_slice(b"\0go120ld");
    obj[96..105].copy_from_slice(b"main.main");
    for (i, start) in [105u32, 105, 105, 105, 126, 126, 126, 126, 126, 126, 126, 126, 134, 134, 142, 142, 142, 146, 148].into_iter().enumerate() {
        obj[20 + 4 * i..24 + 4 * i].copy_from_slice(&start.to_le_bytes());
    }
    obj[105] = 9;
    obj[109] = 96;
    obj[113..118].copy_from_slice(&[1, 0, 1, 0, 16]);
    obj[118] = 4;
    obj[138] = 4;
    assert_eq!(function(&obj), Some((142, 4, &[][..])));
    for n in 0..obj.len() {
        assert!(function(&obj[..n]).is_none());
    }
    for (at, value) in [(96, 0), (113, 0), (115, 2), (116, 1), (118, 8), (138, 12), (20 + 4 * 16, 105)] {
        let mut bad = obj.clone();
        bad[at] = value;
        assert!(function(&bad).is_none());
    }
}
