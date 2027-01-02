//! Check the backend proof and compute a *separate*, stronger digest
//! of the actual generated metadata for verification builds.
//!
//! This is a private wire format. Even METADATA_VERSION doesn't cover every
//! change to it. Accept only the exact compiler audited here.

use crate::hash::Hasher;
use object::read::archive::ArchiveFile;
use std::ops::Range;

const MAGIC: &[u8] = b"rust\0\0\0\x0c";
const VERSION: &[u8] = b"rustc 1.102.0-nightly (8eb778d04 2026-11-12)";
pub(super) const SVH: Range<usize> = 24..40;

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

    /// One entry of the table of dependencies: where its crate hash is.
    fn dependency(&mut self) -> Option<Range<usize>> {
        self.symbol()?;
        let start = self.at;
        self.take(16)?;
        match self.byte()? {
            0 => {}
            1 => {
                self.take(16)?;
            }
            _ => return None,
        }
        self.take(2)?; // kind, is_private
        Some(start..start + 16)
    }

    // For libraries without an interface proof. A verification compile sees
    // fresh dependency SVHs, unlike a normal one. Cover every other byte.
    // This digest is never used to permit a skip.
    fn verification(mut self, deps: usize) -> Option<String> {
        let mut h = Hasher::derive_key("forge relink verification v1");
        h.field(self.bytes.get(..SVH.start)?);
        let mut start = SVH.end;
        for _ in 0..deps {
            let svh = self.dependency()?;
            h.field(self.bytes.get(start..svh.start)?);
            start = svh.end;
        }
        h.field(self.bytes.get(start..)?);
        Some(h.hex())
    }
}

fn little(bytes: &[u8]) -> Option<usize> {
    let mut buf = [0; size_of::<usize>()];
    buf.get_mut(..bytes.len())?.copy_from_slice(bytes);
    Some(usize::from_le_bytes(buf))
}

pub(super) const PARTS: [&str; 5] = [
    "header or dependencies",
    "definitions or types",
    "exported MIR or macros",
    "exported symbols",
    "dependency hashes",
];

pub(super) type Interface = [String; PARTS.len()];

/// Whether rustc kept the metadata of older sources, the parts, and the sorted
/// hashes of the shared generic instances.
pub(super) fn interface(proof: &[u8]) -> Option<(bool, Interface, &[u8])> {
    let (&old, proof) = proof.split_first()?;
    let (parts, instances) = proof.split_at_checked(PARTS.len() * 32)?;
    instances.len().is_multiple_of(INSTANCE).then(|| {
        let part = |i| crate::hash::hex_of(&parts[i * 32..(i + 1) * 32]);
        (old != 0, std::array::from_fn(part), instances)
    })
}

const INSTANCE: usize = 8;

/// A dependent can have left out its own copy of each instance it found. One
/// it didn't know about is only a second copy.
pub(super) fn keeps_instances(old: &[u8], new: &[u8]) -> bool {
    let mut new = new.as_chunks::<INSTANCE>().0.iter();
    old.as_chunks::<INSTANCE>()
        .0
        .iter()
        .all(|instance| new.any(|other| other == instance))
}

/// Verification compiles against fresh dependencies, which changes the last part.
pub(super) fn same_when_fresh(a: &Interface, b: &Interface) -> bool {
    a[..PARTS.len() - 1] == b[..PARTS.len() - 1]
}

/// The digest of everything but the crate hashes.
pub(super) fn generated(bytes: &[u8]) -> Option<String> {
    let (dependencies, count) = dependencies(bytes)?;
    dependencies.verification(count)
}

/// Replace only the LEB128 integers found by rustc's encoders. Changing
/// their width would move other data and invalidate offsets throughout.
pub(super) fn renumber(bytes: &mut [u8], changes: &[(usize, u32)]) -> Option<()> {
    for &(at, mut number) in changes {
        for byte in bytes.get_mut(at..at.checked_add(5)?)? {
            let more = number >= 128;
            if (*byte >= 128) != more {
                return None;
            }
            *byte = (number & 127) as u8 | (u8::from(more) << 7);
            if !more {
                break;
            }
            number >>= 7;
        }
    }
    Some(())
}

/// Replace the hashes of crates below this one. All of them must be there.
pub(super) fn rehash(bytes: &mut [u8], changes: &[(u128, u128)]) -> Option<()> {
    let (mut dependencies, count) = dependencies(bytes)?;
    let mut edits = Vec::new();
    for _ in 0..count {
        let at = dependencies.dependency()?;
        let old = u128::from_le_bytes(bytes.get(at.clone())?.try_into().ok()?);
        if let Some((_, new)) = changes.iter().find(|(known, _)| *known == old) {
            edits.push((at, new.to_le_bytes()));
        }
    }
    if edits.len() != changes.len() {
        return None;
    }
    for (at, new) in edits {
        bytes[at].copy_from_slice(&new);
    }
    Some(())
}

/// The table of dependencies, and its length.
fn dependencies(bytes: &[u8]) -> Option<(Reader<'_>, usize)> {
    let root = little(bytes.get(8..16)?)?;
    let mut r = Reader { bytes, at: 40 };
    if bytes.get(..8)? != MAGIC || r.string()? != VERSION {
        return None;
    }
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
    r.array(&mut last, root)?; // externally implementable items
    let count = Reader { bytes, at: r.at }.number()?;
    r.array(&mut last, root)?; // crate dependencies
    Some((Reader { bytes, at: last? }, count))
}

/// The rlib's lib.rmeta is a wrapped CrateHeader, not just a filename.
/// Its SVH must match. Never patch full embedded metadata.
pub(super) fn stub(file: &std::fs::File, svh: &[u8; 16]) -> Option<u64> {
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
            || bytes.get(SVH)? != svh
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

#[cfg(test)]
mod tests {
    use super::renumber;

    #[test]
    fn a_number_is_only_replaced_by_one_as_long() {
        let bytes = [7, 127, 0x80, 1, 0xff, 0x7f, 9, 0, 0, 0, 0];
        let change = |at, number| {
            let mut bytes = bytes;
            renumber(&mut bytes, &[(at, number)]).map(|()| bytes)
        };
        for (at, number, at_that) in [
            (1, 0, &[0][..]),
            (2, 16383, &[0xff, 0x7f]),
            (4, 128, &[0x80, 1]),
        ] {
            let mut expected = bytes;
            expected[at..][..at_that.len()].copy_from_slice(at_that);
            assert_eq!(change(at, number), Some(expected));
        }
        for (at, number) in [(1, 128), (2, 127), (4, 16384), (9, 1)] {
            assert_eq!(change(at, number), None, "{at} {number}");
        }
    }
}
