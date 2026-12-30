//! Blood 0.0.26 replaces the linker's ad-hoc signature before publishing.
//! Predict the full signed file's digest from the staged bytes. Never accept
//! a digest that omits the signature or any of the load commands.

use crate::sha256::Sha256;
use object::LittleEndian as LE;
use object::macho::{self, LinkeditDataCommand, MachHeader64, SegmentCommand64};
use object::read::macho::MachHeader;

pub(super) fn signed_digest(bytes: &mut [u8], name: &[u8]) -> Option<String> {
    let header = MachHeader64::<LE>::parse(&*bytes, 0).ok()?;
    if header.endian().is_err() || header.filetype.get(LE) != macho::MH_EXECUTE {
        return None;
    }
    let mut commands = header.load_commands(LE, &*bytes, 0).ok()?;
    let mut pos = size_of::<MachHeader64<LE>>();
    let (mut text, mut linkedit, mut signature) = (None, None, None);
    while let Some(cmd) = commands.next().ok()? {
        match cmd.cmd() {
            macho::LC_SEGMENT_64 => {
                let seg = cmd.data::<SegmentCommand64<LE>>().ok()?;
                let start = seg.fileoff.get(LE);
                let len = seg.filesize.get(LE);
                match seg.segname.split(|&b| b == 0).next()? {
                    b"__TEXT" => text = Some((start, len)),
                    b"__LINKEDIT" if start.checked_add(len)? == bytes.len() as u64 => {
                        linkedit = Some((pos, start));
                    }
                    _ => {}
                }
            }
            macho::LC_CODE_SIGNATURE if signature.is_none() => {
                let sig = cmd.data::<LinkeditDataCommand<LE>>().ok()?;
                signature = Some((
                    pos,
                    sig.dataoff.get(LE) as usize,
                    sig.datasize.get(LE) as usize,
                ));
            }
            macho::LC_CODE_SIGNATURE => return None,
            _ => {}
        }
        pos += cmd.cmdsize() as usize;
    }
    let (sig, end, len) = signature?;
    let (segment, start) = linkedit?;
    let (base, limit) = text?;
    if end < pos
        || !end.is_multiple_of(16)
        || end.checked_add(len)? != bytes.len()
        || start > end as u64
    {
        return None;
    }

    // One v0x20400 CodeDirectory with a NUL-terminated identifier and
    // SHA-256 slots for 4 KiB pages. Page zero includes the new sizes.
    let pages = end.div_ceil(4096);
    let hashes = 88 + name.len() + 1;
    let size = u32::try_from(20 + hashes + pages * 32).ok()?;
    let file_size = end as u64 + u64::from(size) - start;
    bytes[sig + 12..sig + 16].copy_from_slice(&size.to_le_bytes());
    bytes[segment + 32..segment + 40]
        .copy_from_slice(&file_size.next_multiple_of(16384).to_le_bytes());
    bytes[segment + 48..segment + 56].copy_from_slice(&file_size.to_le_bytes());

    let code = &bytes[..end];
    let mut digest = blake3::Hasher::new();
    digest.update(code);
    for field in [0xfade0cc0, size, 1, 0, 20] {
        digest.update(&field.to_be_bytes());
    }
    for field in [
        0xfade0c02,
        size - 20,
        0x20400,
        0x20002,
        hashes as u32,
        88,
        0,
        pages as u32,
        end as u32,
        0x2002000c,
    ] {
        digest.update(&field.to_be_bytes());
    }
    digest.update(&[0; 24]);
    for field in [base, limit, 1] {
        digest.update(&field.to_be_bytes());
    }
    digest.update(name).update(&[0]);
    for page in code.chunks(4096) {
        let mut hash = Sha256::new();
        hash.update(page);
        digest.update(&hash.finish());
    }
    Some(digest.finalize().to_hex().to_string())
}
