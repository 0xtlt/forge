//! A same-length string edit can also change the address keys of static data
//! referring to it. Go orders these by size and symbol index. Reuse needs
//! the same symbols, the same references, the same sharing within main,
//! and no sharing of the affected definitions with any dependency.
//! Locate the live string through a relocated Go string header, never by
//! searching for its bytes in the image.

use super::goobj::{HASHED, Object, SHORT, protected};
use super::{archive, immediate, le, small};
use crate::arm64_link::{move_key, text_offset};
use crate::sha256::Sha256;
use base64::Engine as _;
use object::{Object as _, ObjectSection, ObjectSymbol};
use std::ops::Range;
use std::path::PathBuf;

const LIMIT: usize = 16;
const MAX_LITERAL: usize = 256;

/// Go object reference (package index, symbol index within that package).
/// SHORT and HASHED have independent number spaces.
type Reference = (usize, usize);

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
    short: Vec<&'a [u8]>,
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
                || !self.short.is_empty() && obj.section(9).as_chunks::<8>().0.iter().any(|key| self.short.contains(&key.as_slice()))
                || obj.section(10).as_chunks::<16>().0.iter().any(|key| self.full.contains(&key.as_slice()))
            {
                return None;
            }
            count += 1;
        }
        (count != 0).then_some(())
    }
}

fn target(reloc: &[u8; 23]) -> Option<Reference> {
    Some((le(reloc, 15)?, le(reloc, 19)?))
}

// A byte constant can switch between MOVZ Xd, #byte and the bitmask
// alias MOV Xd, #byte (ORR Xd, XZR, #imm). Require a 64-bit element,
// a non-wrapping value equal to the exact byte and the same destination.
fn byte_move(word: u32, byte: u8) -> Option<u32> {
    let reg = word & 31;
    if reg == 31 {
        return None;
    }
    if word == 0xd280_0000 | (u32::from(byte) << 5) | reg {
        return Some(reg);
    }
    let ones = ((word >> 10) & 63) + 1;
    if word & 0xffc0_03e0 != 0xb240_03e0 || ones > 8 {
        return None;
    }
    let value = ((1u64 << ones) - 1).rotate_right((word >> 16) & 63);
    (value == u64::from(byte)).then_some(reg)
}

// Go can inline equality with an odd-length literal. Match only
// LDRB Wt, [Xn, #last] followed by CMP Wt, #byte with no shift.
fn tail_test(load: u32, compare: u32, last: usize, byte: u8) -> bool {
    let reg = load & 31;
    reg != 31
        && load & 0xffff_fc00 == 0x3940_0000 | ((last as u32) << 10)
        && compare == 0x7100_001f | (u32::from(byte) << 10) | (reg << 5)
}

fn immediate_edits(
    old: &Object,
    new: &Object,
    checked: &mut [u8],
    image: &[u8],
    edits: &mut Vec<(usize, u8)>,
    literal: &Range<usize>,
) -> Option<()> {
    let last = literal.len().checked_sub(1)?;
    let (old_byte, new_byte) = (old.data[literal.end - 1], new.data[literal.end - 1]);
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
            // ABIInternal STEXT. Allow only SymFlagLeaf and SymFlagLinkname.
            || !matches!(sym[8..13], [1, 0, 1, 0 | 8, 0 | 16])
            || code.len() != le(sym, 13)?
            || !code.len().is_multiple_of(4)
            || code.len() > 64 << 10
        {
            return None;
        }
        let mask = protected(code.len(), old.relocs(i)?)?;
        let before = &old.data[code.clone()];
        let after = &new.data[code.clone()];
        let symbol = [b"_".as_slice(), name].concat();
        let base = text_offset(image, &symbol, code.len())?;
        for at in (0..code.len()).step_by(4) {
            let prev = le(before, at)? as u32;
            let next = le(after, at)? as u32;
            if prev == next {
                continue;
            }
            if mask[at..at + 4].contains(&true) || le(image, base + at)? as u32 != prev {
                return None;
            }
            let moved = move_key(prev, true).is_some_and(|k| move_key(next, true) == Some(k));
            let moved_byte = byte_move(prev, old_byte).is_some_and(|r| byte_move(next, new_byte) == Some(r));
            if !moved && !moved_byte {
                let prior = at.checked_sub(4)?;
                let load = le(before, prior)? as u32;
                if mask[prior..at].contains(&true)
                    || le(image, base + prior)? as u32 != load
                    || !tail_test(load, prev, last, old_byte)
                    || !tail_test(load, next, last, new_byte)
                {
                    return None;
                }
            }
            edits.extend((base + at..).zip(next.to_le_bytes()));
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

fn anchor(obj: &Object, image: &[u8], source: Reference, literal: &[u8], parents: &[usize]) -> Option<usize> {
    let file = object::File::parse(image).ok()?;
    let mut entry = file.symbols().filter(|s| s.name_bytes().ok() == Some(b"_main.main"));
    let sym = entry.next()?;
    if entry.next().is_some() || !sym.is_definition() || sym.kind() != object::SymbolKind::Text || !sym.address().is_multiple_of(4) {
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
            let header_sym = obj.symbol(n)?;
            if header_sym[8..13] != [255, 255, 3, 2, 0] || le(header_sym, 13)? != 16 || le(header_sym, 17)? != 8
                || data.len() != 16 || word(data, 0)? != 0 || word(data, 8)? != literal.len() as u64
            {
                continue;
            }
            let [pointer] = obj.relocs(n)? else { continue };
            if pointer[..7] != [0, 0, 0, 0, 8, 1, 0] || word(pointer, 7)? != 0 || target(pointer)? != source {
                continue;
            }
            let off = le(reloc, 0)?;
            if !off.is_multiple_of(4) || off + 8 > length {
                return None;
            }
            let pair = image.get(at.checked_add(off)?..)?;
            let address = page_address(pair, sym.address().checked_add(off as u64)?)?;
            if !address.is_multiple_of(8) {
                return None;
            }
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

// cmd/internal/hash.New32 domain-separates the compiler's hashes. The
// on-disk key is the first 16 bytes. For a relocation-free string the
// input to cmd/internal/obj.contentHash is size, section 0 and payload
// (our alphabet excludes trailing NULs).
fn go_hash(prefix: &[u8], value: &[u8]) -> [u8; 16] {
    let mut hash = Sha256::new();
    hash.update(&[1]);
    hash.update(prefix);
    hash.update(value);
    hash.finish()[..16].try_into().unwrap()
}

fn valid_literal(group: usize, name: &[u8], value: &[u8], key: &[u8]) -> Option<()> {
    if !(4..=MAX_LITERAL).contains(&value.len())
        || !value.iter().all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-' | b'+'))
    {
        return None;
    }
    let name = name.strip_prefix(b"go:string.")?;
    // cmd/compile/internal/staticdata.StringSym quotes up to 100 bytes.
    // Longer names use a distinct length and digest of just the payload.
    if value.len() > 100 {
        let digest = base64::engine::general_purpose::STANDARD.encode(go_hash(&[], value));
        if name != format!(".gostring.{}.{digest}", value.len()).as_bytes() {
            return None;
        }
    } else if name.strip_prefix(b"\"")?.strip_suffix(b"\"")? != value {
        return None;
    }
    if value.len() <= 8 {
        (group == SHORT && key.len() == 8 && key.strip_prefix(value)?.iter().all(|&b| b == 0)).then_some(())
    } else {
        let mut prefix = [0; 9];
        prefix[..8].copy_from_slice(&(value.len() as u64).to_le_bytes());
        (group == HASHED && key == go_hash(&prefix, value)).then_some(())
    }
}

fn spelling(obj: &Object, (group, index): Reference) -> Option<(Range<usize>, Range<usize>)> {
    let (block, width) = match group {
        SHORT => (4, 8),
        HASHED => (5, 16),
        _ => return None,
    };
    let key = obj.section(block + 5).get(index * width..(index + 1) * width)?;
    let i = obj.first(block) + index;
    let sym = obj.symbol(i)?;
    let name = obj.name(sym)?;
    let payload = obj.payload(i)?;
    if sym[8..13] != [0, 0, 3, 3, 0] || !obj.relocs(i)?.is_empty() || payload.len() != le(sym, 13)? || le(sym, 17)? != 1 {
        return None;
    }
    valid_literal(group, &obj.data[name.clone()], &obj.data[payload.clone()], key)?;
    Some((name, payload))
}

// Every modified full content key must be downstream of this one
// literal in the unchanged graph of relocations.
fn references(obj: &Object, source: Reference, parents: &[usize]) -> Option<()> {
    let mut known = vec![source];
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
    let short = changed::<8>(old.section(9), new.section(9))?;
    let full = changed::<16>(old.section(10), new.section(10))?;
    // Exactly one changed key must name the string. In the full table
    // the string and its referring headers are peers, not separate lists.
    let mut literals = short.iter().map(|&i| (SHORT, i)).chain(full.iter().map(|&i| (HASHED, i)))
        .filter_map(|r| Some((r, spelling(&old, r)?)));
    let (source, (name, data)) = literals.next()?;
    if literals.next().is_some() || short.len() != usize::from(source.0 == SHORT)
        || spelling(&new, source)? != (name.clone(), data.clone()) || old.data[data.clone()] == new.data[data.clone()]
    {
        return None;
    }
    let parents: Vec<_> = full.iter().copied().filter(|&i| (HASHED, i) != source).collect();
    let mut checked = old.data.to_vec();
    let mut edits = Vec::new();
    immediate_edits(&old, &new, &mut checked, image, &mut edits, &data)?;
    for range in [name, data.clone(), old.block[9]..old.block[11]] {
        checked[range.clone()].copy_from_slice(&new.data[range]);
    }
    if checked != new.data {
        return None;
    }
    references(&old, source, &parents)?;
    let pos = anchor(&old, image, source, &old.data[data.clone()], &parents)?;
    // Check both old and new keys, including the full literal key itself,
    // so the edit can neither introduce nor break sharing across packages.
    let mut keys = Keys { short: Vec::new(), full: Vec::new() };
    for obj in [&old, &new] {
        for &i in &short {
            keys.short.push(&obj.section(9)[i * 8..][..8]);
        }
        for &i in &full {
            keys.full.push(&obj.section(10)[i * 16..][..16]);
        }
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
    fn only_a_matching_last_byte_load_and_compare_can_change() {
        let load = 0x3940_2091; // ldrb w17, [x4, #8]
        let cmp = 0x7100_c63f; // cmp w17, #49
        assert!(tail_test(load, cmp, 8, b'1'));
        assert!(tail_test(0x3940_3891, 0x7100_ca3f, 14, b'2'));
        assert!(!tail_test(load, cmp, 9, b'1'));
        assert!(!tail_test(load, cmp, 8, b'2'));
        for bad in [load ^ 1, load ^ (1 << 30), load ^ (1 << 22)] {
            assert!(!tail_test(bad, cmp, 8, b'1'));
        }
        for bad in [cmp ^ 1, cmp ^ (1 << 5), cmp ^ (1 << 22), cmp ^ (1 << 31)] {
            assert!(!tail_test(load, bad, 8, b'1'));
        }
    }

    #[test]
    fn byte_move_requires_exact_value_and_destination() {
        assert_eq!(byte_move(0xd280_0722, b'9'), Some(2));
        assert_eq!(byte_move(0xb27c_07e2, b'0'), Some(2));
        assert_eq!(byte_move(0xb27c_07e3, b'0'), Some(3));
        for bad in [0xb27c_07ff, 0xb27c_07c2, 0xb23c_07e2, 0xb27c_ffe2, 0x927c_07e2, 0xd280_0722] {
            assert_eq!(byte_move(bad, b'0'), None);
        }
    }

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
    fn verify_both_string_tables_and_names() {
        // Keys emitted by the Go 1.27 compiler.
        let key = 0x2b5407125b5fbe257927bafed21fd598_u128.to_be_bytes();
        let name = br#"go:string."0.28.3001""#;
        let value = b"0.28.3001";
        assert_eq!(valid_literal(HASHED, name, value, &key), Some(()));
        assert_eq!(valid_literal(SHORT, name, value, &key), None);
        assert_eq!(valid_literal(HASHED, name, value, &[0; 16]), None);
        assert_eq!(valid_literal(HASHED, name, value, &key[..8]), None);
        assert_eq!(valid_literal(HASHED, name, b"0.28.3002", &key), None);
        assert_eq!(valid_literal(HASHED, br#"go:string."0.28.3002""#, value, &key), None);
        assert_eq!(valid_literal(SHORT, br#"go:string."0.28.2""#, b"0.28.2", b"0.28.2\0\0"), Some(()));
        assert_eq!(valid_literal(SHORT, br#"go:string."0.28.2""#, b"0.28.2", b"0.28.2XX"), None);
        assert_eq!(valid_literal(SHORT, br#"go:string."quote!""#, b"quote!", b"quote!\0\0"), None);
    }

    #[test]
    fn hashed_string_names_also_commit_to_the_length_and_bytes() {
        let value = [b'X'; 101];
        let key = 0x80c90987417158d74f241c6dc37d6190_u128.to_be_bytes();
        let name = b"go:string..gostring.101.m295nbZSvOiYfjVMatfu6g==";
        assert_eq!(valid_literal(HASHED, name, &value, &key), Some(()));
        assert_eq!(valid_literal(HASHED, &name[..name.len() - 1], &value, &key), None);
        let mut bad = *name;
        bad[22] = b'2';
        assert_eq!(valid_literal(HASHED, &bad, &value, &key), None);
        assert_eq!(valid_literal(HASHED, name, &[b'X'; MAX_LITERAL + 1], &key), None);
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
