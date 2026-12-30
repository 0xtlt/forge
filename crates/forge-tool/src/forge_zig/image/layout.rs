//! Narrow incremental link for single-source Apple Silicon executables.
//! Keep the exact Zig load commands, symbol table and SDK choices. The only
//! variable input is MOVZ immediates in _main. Reproduce the linker's OSO
//! debug record, deterministic UUID and ad-hoc CodeDirectory for this object.

use crate::arm64_link::Immediates;
use crate::hash::Hasher;
use crate::sha256::Sha256;
use object::{Object, ObjectSection, ObjectSymbol};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

pub(super) struct Layout {
    pub id: String,
    words: Immediates,
    object: Vec<u8>,
    mtime: u64,
}

impl Layout {
    pub(super) fn read(common: &str, path: &Path, bytes: &mut [u8]) -> Option<Self> {
        if bytes.len() > 1 << 20 {
            return None;
        }
        let file = object::File::parse(&*bytes).ok()?;
        let text = file.section_by_name("__text")?;
        let (start, len) = text.file_range()?;
        // Require _main to be the first symbol, and stop at the very next
        // text symbol. Reject aliases, non-word and unrecognized fixups.
        let mut main = false;
        let mut end = len;
        for symbol in file.symbols().filter(|s| s.section_index() == Some(text.index())) {
            let at = symbol.address().checked_sub(text.address())?;
            if at == 0 {
                if main || symbol.name_bytes().ok()? != b"_main" || !symbol.is_global() || symbol.kind() != object::SymbolKind::Text {
                    return None;
                }
                main = true;
            } else {
                end = end.min(at);
            }
        }
        if !main || end > 64 << 10 || !end.is_multiple_of(4) {
            return None;
        }
        let mut protected = vec![false; end as usize];
        for (at, relocation) in text.relocations() {
            if at < end {
                if !at.is_multiple_of(4) || relocation.size() != 32 {
                    return None;
                }
                protected.get_mut(at as usize..at as usize + 4)?.fill(true);
            }
        }
        let object = path.canonicalize().ok()?.into_os_string().into_encoded_bytes();
        let mtime = u64::try_from(path.metadata().ok()?.mtime()).ok()?;
        let code = bytes.get_mut(start as usize..start.checked_add(end)? as usize)?;
        let words = Immediates::mask(code, &protected)?;
        let mut h = Hasher::derive_key("forge zig libSystem arm64 layout v1");
        h.field(common);
        h.field(bytes);
        Some(Self { id: h.hex(), words, object, mtime })
    }

    /// Check the full-link template before recording it. A hit must
    /// actually change code. A damaged exact entry is still a miss.
    pub(super) fn apply(&self, bytes: &mut [u8], edit: bool) -> Option<()> {
        if bytes.len() > 1 << 20 || le(bytes, 0)? != 0xfeedfacf || le(bytes, 4)? != 0x0100000c || le(bytes, 12)? != 2 {
            return None;
        }
        let (mut uuid, mut symbols, mut signature) = (None, None, None);
        let mut pos = 32;
        for _ in 0..le(bytes, 16)? {
            let size = le(bytes, pos + 4)?;
            if size < 8 || pos + size > bytes.len() {
                return None;
            }
            match le(bytes, pos)? {
                2 if size == 24 && symbols.is_none() => symbols = Some(pos),
                0x1b if size == 24 && uuid.is_none() => uuid = Some(pos + 8),
                0x1d if size == 16 && signature.is_none() => signature = Some((le(bytes, pos + 8)?, le(bytes, pos + 12)?)),
                2 | 0x1b | 0x1d => return None,
                _ => {}
            }
            pos += size;
        }
        let (end, len) = signature?;
        if end < pos || end + len != bytes.len() {
            return None;
        }
        let changes = self.words.changes(bytes, b"_main")?;
        if edit == changes.is_empty() {
            return None;
        }
        let (image, sig) = bytes.split_at_mut(end);
        let at = uuid?;
        let old: [u8; 16] = image.get(at..at + 16)?.try_into().ok()?;
        image[at..at + 16].fill(0);
        if zig_uuid(image) != old {
            return None;
        }
        self.debug_object(image, symbols?, edit)?;
        for (offset, word) in changes {
            image.get_mut(offset..offset + 4)?.copy_from_slice(&word.to_le_bytes());
        }
        let value = zig_uuid(image);
        image[at..at + 16].copy_from_slice(&value);
        sign(image, sig, edit)
    }

    // One N_OSO entry, with a same-length path into the current private
    // workspace. No changes to the size or shape of the string table.
    fn debug_object(&self, image: &mut [u8], cmd: usize, edit: bool) -> Option<()> {
        let start = le(image, cmd + 8)?;
        let strings = le(image, cmd + 16)?;
        let len = le(image, cmd + 20)?;
        let syms = image.get(start..start + 16 * le(image, cmd + 12)?)?;
        let mut matches = syms.as_chunks::<16>().0.iter().enumerate().filter(|(_, s)| s[4] == 0x66);
        let (index, sym) = matches.next()?;
        if matches.next().is_some() || sym[5..8] != [0, 1, 0] {
            return None;
        }
        let off = le(sym, 0)?;
        let names = image.get(strings..strings + len)?;
        let name = names.get(off..)?.split(|b| *b == 0).next()?;
        let stamp = start + index * 16 + 8;
        if name.len() != self.object.len() || names.get(off + name.len())? != &0 || !name.starts_with(b"/") || !name.ends_with(b".o") {
            return None;
        }
        if !edit && (name != self.object || image.get(stamp..stamp + 8)? != self.mtime.to_le_bytes()) {
            return None;
        }
        image[stamp..stamp + 8].copy_from_slice(&self.mtime.to_le_bytes());
        image[strings + off..strings + off + self.object.len()].copy_from_slice(&self.object);
        Some(())
    }
}

fn le(data: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?) as usize)
}

// src/link/MachO/uuid.zig in Zig 0.16 and 0.17. Our 1 MiB cap means the
// linker has exactly one chunk. This is only the Mach-O debug identifier.
fn zig_uuid(image: &[u8]) -> [u8; 16] {
    fn md5(input: &[u8]) -> [u8; 16] {
        unsafe extern "C" {
            fn CC_MD5(input: *const u8, len: u32, output: *mut u8) -> *mut u8;
        }
        let mut digest = [0; 16];
        // SAFETY: the input is bounded to one MiB, and the result is 16 bytes.
        unsafe { CC_MD5(input.as_ptr(), input.len() as u32, digest.as_mut_ptr()) };
        digest
    }
    let mut uid = md5(&md5(image));
    uid[6] = (uid[6] & 15) | 0x30;
    uid[8] = (uid[8] & 63) | 0x80;
    uid
}

// Only the linker's single, ad-hoc SHA-256 directory with 16 KiB pages.
fn sign(image: &[u8], sig: &mut [u8], edit: bool) -> Option<()> {
    let be = |at: usize| Some(u32::from_be_bytes(sig.get(at..at + 4)?.try_into().ok()?) as usize);
    let len = be(4)?;
    let hashes = 20 + be(36)?;
    let pages = image.len().div_ceil(16384);
    if be(0)? != 0xfade0cc0
        || be(8)? != 1
        || be(12)? != 0
        || be(16)? != 20
        || be(20)? != 0xfade0c02
        || be(24)? + 20 != len
        || be(28)? != 0x20400
        || be(32)? != 0x20002
        || be(40)? != 88
        || be(44)? != 0
        || be(48)? != pages
        || be(52)? != image.len()
        || sig.get(56..60)? != [32, 2, 0, 14]
        || hashes <= 108
        || hashes + 32 * pages != len
        || len > sig.len()
        || sig[len..].iter().any(|b| *b != 0)
    {
        return None;
    }
    for (page, slot) in image.chunks(16384).zip(sig[hashes..len].as_chunks_mut::<32>().0) {
        let mut h = Sha256::new();
        h.update(page);
        let hash = h.finish();
        if !edit && *slot != hash {
            return None;
        }
        slot.copy_from_slice(&hash);
    }
    Some(())
}
