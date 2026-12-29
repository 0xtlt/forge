//! A short string edit can also change the address keys of static data
//! referring to it. Go orders these by size and symbol index. Reuse needs
//! the same symbols, the same references, the same sharing within main,
//! and no sharing of the affected definitions with any dependency.
//! Locate the live string through a relocated Go string header, never by
//! searching for its bytes in the image.

use super::goobj::{HASHED, Object, SHORT, protected};
use super::{Immediates, archive, immediate, le, small};
use object::{Object as _, ObjectSection, ObjectSymbol};
use std::ops::Range;
use std::path::PathBuf;

const LIMIT: usize = 16;

fn changed<const N: usize>(old: &[u8], new: &[u8]) -> Option<Vec<usize>> {
    if old.len() != new.len() || !old.len().is_multiple_of(N) {
        return None;
    }
    let old = old.as_chunks::<N>().0;
    let new = new.as_chunks::<N>().0;
    let mut indices = Vec::new();
    for (i, (a, b)) in old.iter().zip(new).enumerate() {
        if a == b {
            continue;
        }
        // Every pair of symbols must still compare equal or unequal as
        // before, including two identical, changed static string headers.
        if indices.len() == LIMIT || old.iter().zip(new).any(|(x, y)| (a == x) != (b == y)) {
            return None;
        }
        indices.push(i);
    }
    Some(indices)
}

struct Keys<'a> {
    short: [&'a [u8]; 2],
    full: Vec<&'a [u8]>,
}

impl Keys<'_> {
    fn independent(&self, bytes: &[u8], prefix: &[u8]) -> Option<()> {
        let mut members = bytes.strip_prefix(b"!<arch>\n")?;
        let mut count = 0;
        while !members.is_empty() {
            let (header, bytes) = members.split_at_checked(60)?;
            if &header[58..] != b"\x60\n" {
                return None;
            }
            let size: usize = std::str::from_utf8(&header[48..58]).ok()?.trim().parse().ok()?;
            let (body, rest) = bytes.split_at_checked(size)?;
            members = rest.get(size & 1..)?;
            body.strip_prefix(prefix)?;
            if count == 0 && std::str::from_utf8(&header[..16]).ok()?.trim_end() == "__.PKGDEF" {
                continue;
            }
            let start = memchr::memmem::find(body, b"\n!\n\0go120ld")? + 3;
            let obj = Object::parse(&body[start..])?;
            if !obj.section(9).len().is_multiple_of(8)
                || !obj.section(10).len().is_multiple_of(16)
                || obj.section(9).as_chunks::<8>().0.iter().any(|key| self.short.contains(&key.as_slice()))
                || obj.section(10).as_chunks::<16>().0.iter().any(|key| self.full.contains(&key.as_slice()))
            {
                return None;
            }
            count += 1;
        }
        (count != 0).then_some(())
    }
}

fn target(reloc: &[u8; 23]) -> Option<(usize, usize)> {
    Some((le(reloc, 15)?, le(reloc, 19)?))
}

fn immediate_edits(old: &Object, new: &Object, checked: &mut [u8], image: &[u8], edits: &mut Vec<(usize, u8)>) -> Option<()> {
    for i in 0..old.first(4) {
        let code = old.payload(i)?;
        if old.data[code.clone()] == new.data[code.clone()] {
            continue;
        }
        let sym = old.symbol(i)?;
        let name = &old.data[old.name(sym)?];
        let tail = name.strip_prefix(b"main.")?;
        if tail.is_empty()
            || !tail.iter().all(|&b| b.is_ascii_alphanumeric() || b == b'_')
            || !matches!(sym[8..13], [1, 0, 1, 0, 0 | 16])
            || code.len() != le(sym, 13)?
            || code.len() > 64 << 10
        {
            return None;
        }
        let mask = protected(code.len(), old.relocs(i)?)?;
        let mut before = old.data[code.clone()].to_vec();
        let mut after = new.data[code.clone()].to_vec();
        let prev = Immediates::mask_with_movk(&mut before, &mask)?;
        let next = Immediates::mask_with_movk(&mut after, &mask)?;
        let symbol = [b"_".as_slice(), name].concat();
        if before != after || !prev.changes(image, &symbol)?.is_empty() {
            return None;
        }
        for (off, word) in next.changes(image, &symbol)? {
            edits.extend((off..).zip(word.to_le_bytes()));
        }
        checked[code.clone()].copy_from_slice(&new.data[code]);
    }
    Some(())
}

fn located(file: &object::File<'_>, segment: &str, address: u64, size: usize) -> Option<usize> {
    for section in file.sections() {
        if section.name().ok()? == "__rodata"
            && section.segment_name().ok()? == Some(segment)
            && let Some(offset) = address.checked_sub(section.address())
            && let Some((base, length)) = section.file_range()
            && offset.checked_add(size as u64)? <= length
        {
            return base.checked_add(offset)?.try_into().ok();
        }
    }
    None
}

// R_ADDRARM64, an ADRP followed by ADD of the low twelve bits.
fn page_address(pair: &[u8], pc: u64) -> Option<u64> {
    let a = le(pair, 0)? as u32;
    let b = le(pair, 4)? as u32;
    if a & 0x9f00_0000 != 0x9000_0000 || b & 0xffc0_0000 != 0x9100_0000 || a & 31 != (b >> 5) & 31 || a & 31 != b & 31 || a & 31 == 31 {
        return None;
    }
    let pages = (((a >> 5) & 0x7ffff) << 2) | ((a >> 29) & 3);
    let signed = ((pages << 11) as i32) >> 11;
    (pc & !4095).checked_add_signed(i64::from(signed) * 4096)?.checked_add(u64::from((b >> 10) & 4095))
}

fn word(bytes: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(off..off + 8)?.try_into().ok()?))
}

fn anchor(obj: &Object, image: &[u8], short: usize, literal: &[u8], parents: &[usize]) -> Option<usize> {
    let file = object::File::parse(image).ok()?;
    let mut entry = file.symbols().filter(|s| s.name_bytes().ok() == Some(b"_main.main"));
    let sym = entry.next()?;
    if entry.next().is_some() || !sym.is_definition() || sym.kind() != object::SymbolKind::Text {
        return None;
    }
    let text = file.section_by_index(sym.section_index()?).ok()?;
    if text.name().ok()? != "__text" || text.segment_name().ok()? != Some("__TEXT") {
        return None;
    }
    let (base, size) = text.file_range()?;
    let offset = sym.address().checked_sub(text.address())?;
    let at = usize::try_from(base.checked_add(offset)?).ok()?;
    let mut found = None;
    for i in 0..obj.first(4) {
        let s = obj.symbol(i)?;
        if le(s, 0)? != 9 || &obj.data[obj.name(s)?] != b"main.main" {
            continue;
        }
        let length = obj.payload(i)?.len();
        if s[8..13] != [1, 0, 1, 0, 16] || offset.checked_add(length as u64)? > size {
            return None;
        }
        for reloc in obj.relocs(i)? {
            let (group, index) = target(reloc)?;
            if group != HASHED || !parents.contains(&index) || reloc[4..7] != [8, 3, 0] || word(reloc, 7)? != 0 {
                continue;
            }
            let n = obj.first(5) + index;
            let data = &obj.data[obj.payload(n)?];
            if obj.symbol(n)?[8..13] != [255, 255, 3, 2, 0] || data.len() != 16 || word(data, 0)? != 0 || word(data, 8)? != literal.len() as u64 {
                continue;
            }
            let [pointer] = obj.relocs(n)? else { continue };
            if pointer[..7] != [0, 0, 0, 0, 8, 1, 0] || word(pointer, 7)? != 0 || target(pointer)? != (SHORT, short) {
                continue;
            }
            let off = le(reloc, 0)?;
            if !off.is_multiple_of(4) || off + 8 > length {
                return None;
            }
            let pair = image.get(at.checked_add(off)?..)?;
            let address = page_address(pair, sym.address().checked_add(off as u64)?)?;
            let header = located(&file, "__DATA_CONST", address, 16)?;
            if word(image, header + 8)? != literal.len() as u64 {
                return None;
            }
            let pos = located(&file, "__TEXT", word(image, header)?, literal.len())?;
            if image.get(pos..pos + literal.len())? != literal || found.replace(pos).is_some_and(|prior| prior != pos) {
                return None;
            }
        }
    }
    found
}

fn spelling(obj: &Object, index: usize) -> Option<(Range<usize>, Range<usize>)> {
    let i = obj.first(4) + index;
    let sym = obj.symbol(i)?;
    let name = obj.name(sym)?;
    let payload = obj.payload(i)?;
    let value = &obj.data[payload.clone()];
    let key = obj.section(9).get(index * 8..index * 8 + 8)?;
    if sym[8..13] != [0, 0, 3, 3, 0]
        || !obj.relocs(i)?.is_empty()
        || value.len() != le(sym, 13)?
        || !(4..=8).contains(&value.len())
        || !value.iter().all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'+'))
        || obj.data[name.clone()].strip_prefix(b"go:string.\"")?.strip_suffix(b"\"")? != value
        || !key.strip_prefix(value)?.iter().all(|&b| b == 0)
    {
        return None;
    }
    Some((name, payload))
}

// Every modified full content key must be downstream of this one
// literal in the unchanged graph of relocations.
fn references(obj: &Object, short: usize, parents: &[usize]) -> Option<()> {
    let mut known = vec![(SHORT, short)];
    for _ in 0..parents.len() {
        let before = known.len();
        for &idx in parents {
            if !known.contains(&(HASHED, idx)) && obj.relocs(obj.first(5) + idx)?.iter().any(|r| target(r).is_some_and(|t| known.contains(&t))) {
                known.push((HASHED, idx));
            }
        }
        if before == known.len() {
            break;
        }
    }
    (known.len() == parents.len() + 1).then_some(())
}

fn normalized(bytes: &mut [u8], id: &str, version: &str) -> Option<Range<usize>> {
    let ids = archive(bytes, id, version)?;
    let body = immediate::verified(bytes, ids, id)?;
    for at in ids {
        bytes[at..at + 41].fill(0);
    }
    Some(body)
}

pub(super) fn changes(prev: &mut [u8], next: &[u8], old_id: &str, new_id: &str, version: &str, image: &[u8], deps: &[PathBuf]) -> Option<Vec<(usize, u8)>> {
    if prev.len() != next.len() || next.is_empty() || next.len() > 1 << 20 {
        return None;
    }
    let mut next = next.to_vec();
    let body = normalized(prev, old_id, version)?;
    if normalized(&mut next, new_id, version)? != body || prev[..body.start] != next[..body.start] || prev[body.end..] != next[body.end..] {
        return None;
    }
    let old = Object::parse(&prev[body.clone()])?;
    let new = Object::parse(&next[body])?;
    if old.block != new.block || old.section(9).len() != (old.first(5) - old.first(4)) * 8 || old.section(10).len() != (old.first(6) - old.first(5)) * 16 {
        return None;
    }
    let [short] = *changed::<8>(old.section(9), new.section(9))?.as_slice() else { return None };
    let parents = changed::<16>(old.section(10), new.section(10))?;
    let (name, data) = spelling(&old, short)?;
    if spelling(&new, short)? != (name.clone(), data.clone()) {
        return None;
    }
    let mut checked = old.data.to_vec();
    let mut edits = Vec::new();
    immediate_edits(&old, &new, &mut checked, image, &mut edits)?;
    for range in [name, data.clone(), old.block[9]..old.block[11]] {
        checked[range.clone()].copy_from_slice(&new.data[range]);
    }
    if checked != new.data {
        return None;
    }
    references(&old, short, &parents)?;
    let pos = anchor(&old, image, short, &old.data[data.clone()], &parents)?;
    let mut keys = Keys { short: [&old.section(9)[short * 8..][..8], &new.section(9)[short * 8..][..8]], full: Vec::new() };
    for &i in &parents {
        keys.full.push(&old.section(10)[i * 16..][..16]);
        keys.full.push(&new.section(10)[i * 16..][..16]);
    }
    let prefix = format!("go object darwin arm64 {version} ");
    for path in deps {
        keys.independent(&small(path, 64 << 20)?, prefix.as_bytes())?;
    }
    edits.extend((pos..).zip(new.data[data].iter().copied()));
    Some(edits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disallow_new_aliases_splits_and_partial_keys() {
        let old = b"aaaabbbbccccaaaa";
        assert_eq!(changed::<4>(old, b"ddddbbbbccccdddd"), Some(vec![0, 3]));
        assert_eq!(changed::<4>(old, b"ddddbbbbccccaaaa"), None);
        assert_eq!(changed::<4>(old, b"bbbbbbbbccccbbbb"), None);
        assert_eq!(changed::<4>(old, b"ddddbbbbccccddd"), None);
        assert_eq!(changed::<4>(b"abc", b"xyz"), None);
        assert_eq!(changed::<4>(&[0; 68], &[1; 68]), None);
    }

    #[test]
    fn resolve_only_matching_adrp_and_add_pairs() {
        let addr = |a: u32, b: u32| page_address(&[a.to_le_bytes(), b.to_le_bytes()].concat(), 0x1000_4ff8);
        assert_eq!(addr(0x9000_0002, 0x9100_6042), Some(0x1000_4018));
        assert_eq!(addr(0xb000_0002, 0x9100_6042), Some(0x1000_5018));
        assert_eq!(addr(0xf0ff_ffe2, 0x9100_6042), Some(0x1000_3018));
        for (a, b) in [(0xd000_0002, 0x9100_6043), (0x9000_0001, 0x9100_6042), (0x1000_0002, 0x9100_6042), (0x9000_0002, 0x9140_6042)] {
            assert_eq!(addr(a, b), None);
        }
        assert_eq!(page_address(&[0; 7], 4096), None);
    }
}
