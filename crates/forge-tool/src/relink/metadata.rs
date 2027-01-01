//! The negative space of rustc_metadata/src/rmeta/encoder.rs. Keep *all*
//! bytes except the SVH, the source map (guarded separately by the backend)
//! and positions in three diagnostic tables. In particular we don't need
//! to know what queries produced the remaining bytes.
//!
//! This is a private wire format. Even METADATA_VERSION doesn't cover every
//! change to it. Accept only the exact compiler audited here.

use crate::hash::Hasher;
use object::read::archive::ArchiveFile;

const MAGIC: &[u8] = b"rust\0\0\0\x0c";
const VERSION: &[u8] = b"rustc 1.102.0-nightly (8eb778d04 2026-11-12)";
pub(super) const SVH: std::ops::Range<usize> = 24..40;

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let start = self.at;
        self.at = start.checked_add(n)?;
        self.bytes.get(start..self.at)
    }

    fn byte(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn number(&mut self) -> Option<usize> {
        let mut n = 0;
        for shift in (0..usize::BITS - 6).step_by(7) {
            let byte = self.byte()?;
            n |= usize::from(byte & 127) << shift;
            if byte < 128 {
                return Some(n);
            }
        }
        None
    }

    fn string(&mut self) -> Option<&'a [u8]> {
        let len = self.number()?;
        let s = self.take(len)?;
        (self.byte()? == 0xc1).then_some(s)
    }

    fn symbol(&mut self) -> Option<()> {
        match self.byte()? {
            0 => self.string().map(drop),
            1 | 2 => self.number().map(drop),
            _ => None,
        }
    }

    fn array(&mut self, last: &mut Option<usize>, root: usize) -> Option<()> {
        if self.number()? != 0 {
            let distance = self.number()?;
            *last = Some(match *last {
                None => root.checked_sub(distance)?,
                Some(pos) => pos.checked_add(distance)?,
            });
        }
        Some(())
    }

    // A verification compile sees fresh dependency SVHs, unlike the
    // would-be hit. Compare every other byte (even diagnostic positions).
    // This digest is never used to permit a skip.
    fn verification(mut self, deps: usize) -> Option<String> {
        let mut h = Hasher::derive_key("forge relink verification v1");
        h.field(self.bytes.get(..SVH.start)?);
        let mut start = SVH.end;
        for _ in 0..deps {
            self.symbol()?;
            h.field(self.bytes.get(start..self.at)?);
            self.take(16)?;
            start = self.at;
            match self.byte()? {
                0 => {}
                1 => {
                    self.take(16)?;
                }
                _ => return None,
            }
            self.take(2)?; // kind, is_private
        }
        h.field(self.bytes.get(start..)?);
        Some(h.hex())
    }

    // LazyTable: width/sparse, len, distance. Only the selected tables
    // need decoding. Sparse indexes precede the packed nonzero entries.
    fn table(&mut self, last: &mut usize, read: bool) -> Option<&'a [u8]> {
        let width = self.number()?;
        let len = self.number()?;
        *last = last.checked_add(self.number()?)?;
        if !read || width < 2 {
            return Some(&[]);
        }
        let mut table = Reader {
            bytes: self.bytes,
            at: *last,
        };
        if width & 1 != 0 {
            table.take(len.div_ceil(64).checked_mul(12)?)?;
        }
        // The next table starts immediately after this one.
        let mut next = Reader {
            bytes: self.bytes,
            at: self.at,
        };
        next.number()?;
        next.number()?;
        let end = last.checked_add(next.number()?)?;
        table.bytes.get(table.at..end)
    }

    fn span(&mut self, normalized: &mut [u8]) -> Option<()> {
        let tag_at = self.at;
        let tag = self.byte()?;
        let len = usize::from(tag >> 3);
        if tag & 3 == 3 {
            self.take(len)?; // reference to an earlier span, kept verbatim
            return Some(());
        }
        if tag & 4 == 0 {
            self.number()?;
        }
        if tag & 3 == 2 {
            return Some(());
        }
        let start = self.at;
        self.number()?;
        if len == 31 {
            self.number()?;
        }
        if tag & 3 == 0 {
            // The crate definition itself spans the entire file. Keep
            // contexts, file indices and the widths of both varints.
            if len < 31 {
                *normalized.get_mut(tag_at)? &= 7;
            }
            for b in normalized.get_mut(start..self.at)? {
                *b &= 128;
            }
        }
        self.number()?;
        if tag & 3 == 1 {
            self.number()?;
        }
        Some(())
    }
}

fn little(bytes: &[u8]) -> Option<usize> {
    let mut buf = [0; size_of::<usize>()];
    buf.get_mut(..bytes.len())?.copy_from_slice(bytes);
    Some(usize::from_le_bytes(buf))
}

pub(super) fn interface(bytes: &[u8], proof: &[u8]) -> Option<(String, String)> {
    let root = little(bytes.get(8..16)?)?;
    let mut r = Reader { bytes, at: 40 };
    if bytes.get(..8)? != MAGIC || r.string()? != VERSION || proof.len() != 32 {
        return None;
    }
    let mut normalized = bytes.to_vec();
    r.at = root;
    // CrateHeader, stable_crate_id, panic strategies, edition, allocator flags.
    if r.byte()? != 0 {
        return None;
    }
    r.string()?;
    r.symbol()?;
    if r.take(2)? != [0, 0] {
        return None;
    }
    r.take(8)?;
    if r.byte()? == 1 {
        r.byte()?;
    }
    r.take(6)?;
    let mut last = None;
    let mut verification = None;
    for array in 0..17 {
        let at = r.at;
        let first = last.is_none();
        r.array(&mut last, root)?;
        if array == 1 {
            let count = Reader { bytes, at }.number()?;
            verification = Some(Reader { bytes, at: last? }.verification(count)?);
        }
        // Only the first lazy distance is relative to the root. Replace
        // it by the absolute location so growing the line map is harmless.
        if first && let Some(pos) = last {
            let mut offset = Reader { bytes, at };
            offset.number()?;
            normalized[offset.at..r.at].fill(0);
            normalized[8..16].copy_from_slice(&(pos as u64).to_le_bytes());
        }
    }
    if r.byte()? != 0 {
        return None; // proc macro data
    }
    let mut pos = last?;
    for table in 0..82 {
        let selected = matches!(table, 27 | 28 | 55); // def_span, def_ident_span, fn_arg_idents
        let mut width = Reader { bytes, at: r.at };
        let width = width.number()? >> 1;
        let entries = r.table(&mut pos, selected)?;
        if entries.is_empty() {
            continue;
        }
        if width == 0 || !entries.len().is_multiple_of(width) {
            return None;
        }
        for entry in entries.chunks_exact(width) {
            let (at, count) = if table == 55 {
                // LazyArray interleaves the little-endian offset and length.
                let mut pair = [0u8; 16];
                for (i, &b) in entry.iter().enumerate() {
                    *pair.get_mut(i / 2 + 8 * (i % 2))? = b;
                }
                (little(&pair[..8])?, little(&pair[8..])?)
            } else {
                (little(entry)?, 1)
            };
            if at != 0 {
                let mut value = Reader { bytes, at };
                for _ in 0..count {
                    if table == 55 {
                        match value.byte()? {
                            0 => continue,
                            1 => value.symbol()?,
                            _ => return None,
                        }
                    }
                    value.span(&mut normalized)?;
                }
            }
        }
    }
    let mut last = Some(pos);
    for _ in 0..5 {
        r.array(&mut last, root)?;
    }
    let mut pos = last?;
    for _ in 0..3 {
        r.table(&mut pos, false)?;
    }
    pos = pos.checked_add(r.number()?)?; // def_path_hash_map
    let width = r.number()?;
    let files = r.number()?;
    if width & 1 != 0 || width < 2 || files == 0 {
        return None;
    }
    let distance = r.at;
    let index = pos.checked_add(r.number()?)?;
    let mut offsets = Reader { bytes, at: index };
    let mut h = Hasher::derive_key("forge relink interface v1");
    h.field(proof);
    for i in 0..files {
        let at = little(offsets.take(width / 2)?)?;
        if i == 0 {
            h.field(normalized.get(8..16)?);
            h.field(normalized.get(40..at)?);
        }
        // Preserve the source file identity and its index. The backend
        // guards the omitted hashes, lengths, line and character maps.
        let mut name = Reader { bytes, at };
        if name.take(2)? != [0, 0] {
            return None;
        }
        for _ in 0..3 {
            name.string()?;
        }
        name.byte()?;
        h.field(bytes.get(at..name.at)?);
    }
    h.field(bytes.get(offsets.at..root)?); // target modifiers, etc.
    h.field(normalized.get(root..distance)?);
    h.field(bytes.get(r.at..)?);
    Some((h.hex(), verification?))
}

/// The rlib's lib.rmeta is a wrapped CrateHeader, not just a filename.
/// Its SVH must match. Never patch full embedded metadata.
pub(super) fn stub(file: &std::fs::File, meta: &[u8]) -> Option<u64> {
    let data = object::ReadCache::new(file);
    let archive = &data;
    let mut found = None;
    for entry in ArchiveFile::parse(archive).ok()?.members() {
        let entry = entry.ok()?;
        if entry.name() != b"lib.rmeta" {
            continue;
        }
        let member = entry.data(archive).ok()?;
        let offset = memchr::memmem::find(member, MAGIC)?;
        let bytes = member.get(offset..)?;
        let mut r = Reader { bytes, at: 40 };
        if found.is_some()
            || r.string()? != VERSION
            || little(bytes.get(8..16)?)? != r.at
            || little(bytes.get(16..24)?)? != 0
            || bytes.get(SVH)? != meta.get(SVH)?
            || r.byte()? != 0
        {
            return None;
        }
        r.string()?;
        r.symbol()?;
        if r.take(15)? != b"\0\x01rust-end-file" {
            return None;
        }
        found = Some(entry.file_range().0 + (offset + SVH.start) as u64);
    }
    found
}
