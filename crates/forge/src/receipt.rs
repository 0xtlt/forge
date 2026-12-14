//! Strict ELF/archive inspection for the local build receipt. Keep object
//! parsing here alongside the facade's other rlib readers.
use object::{Object, ObjectSection, ObjectSegment, SectionFlags, SegmentFlags, elf};
use object::read::{archive::ArchiveFile, elf::ElfFile64};
use std::collections::BTreeMap;

pub fn members(data: &[u8]) -> Option<BTreeMap<&str, std::borrow::Cow<'_, [u8]>>> {
    if !data.starts_with(b"!<arch>\n") { return None }
    let archive = ArchiveFile::parse(data).ok()?;
    let mut members = BTreeMap::new();
    for member in archive.members() {
        let member = member.ok()?;
        let name = std::str::from_utf8(member.name()).ok()?;
        // ar guarantees only two-byte alignment; the ELF64 reader may
        // require eight. Do not mistake an unaligned object for missing data.
        let bytes = member.data(data).ok()?;
        let aligned = if bytes.as_ptr().cast::<u64>().is_aligned() {
            std::borrow::Cow::Borrowed(bytes)
        } else {
            std::borrow::Cow::Owned(bytes.to_vec())
        };
        if name.is_empty() || name.contains(['/', '(', ')', '\n', '\t']) || members.insert(name, aligned).is_some() {
            return None;
        }
    }
    Some(members)
}

fn linux(data: &[u8]) -> Option<ElfFile64<'_>> {
    let file = ElfFile64::parse(data).ok()?;
    (file.is_little_endian() && file.architecture() == object::Architecture::X86_64).then_some(file)
}

pub fn relocatable(data: &[u8]) -> bool {
    linux(data).is_some_and(|file| file.kind() == object::ObjectKind::Relocatable)
}

// The metadata exception must not smuggle target code in an rlib.
pub fn metadata_only(data: &[u8]) -> bool {
    linux(data).is_some_and(|file| file.kind() == object::ObjectKind::Relocatable && file.sections().all(|s| {
        s.size() == 0 || matches!(s.flags(), SectionFlags::Elf { sh_flags } if sh_flags & u64::from(elf::SHF_ALLOC) == 0)
    }))
}

/// A complete, unmerged read-only input section. No symbol, debug string,
/// substring, synthetic padding or relocation can establish this identity.
pub fn literal<'a>(data: &'a [u8], bytes: &[u8]) -> Option<&'a str> {
    let file = linux(data)?;
    if bytes.is_empty() || file.kind() != object::ObjectKind::Relocatable { return None }
    let mut found = None;
    for section in file.sections() {
        if section.kind() != object::SectionKind::ReadOnlyData || section.data().ok()? != bytes { continue }
        let name = section.name().ok()?;
        if !name.starts_with(".rodata.") || found.is_some() || section.relocations().next().is_some()
            || !matches!(section.flags(), SectionFlags::Elf { sh_flags } if sh_flags == u64::from(elf::SHF_ALLOC)) { return None }
        found = Some(name);
    }
    let name = found?;
    (file.sections().filter(|s| s.name().ok() == Some(name)).count() == 1).then_some(name)
}

/// Check both the output section and the file-backed PT_LOAD mapping.
pub fn loaded_offset(elf: &[u8], address: u64, bytes: &[u8]) -> Option<u64> {
    let file = linux(elf)?;
    if !matches!(file.kind(), object::ObjectKind::Executable | object::ObjectKind::Dynamic) { return None }
    let mut offset = None;
    for segment in file.segments() {
        if let Some(slice) = segment.data_range(address, bytes.len() as u64).ok()? {
            if offset.is_some() || slice != bytes || !matches!(segment.flags(), SegmentFlags::Elf { p_flags } if p_flags == elf::PF_R) { return None }
            offset = Some(segment.file_range().0.checked_add(address.checked_sub(segment.address())?)?);
        }
    }
    let offset = offset?;
    let mut found = false;
    for section in file.sections() {
        if !matches!(section.flags(), SectionFlags::Elf { sh_flags } if sh_flags & u64::from(elf::SHF_ALLOC) != 0) { continue }
        if let Some(slice) = section.data_range(address, bytes.len() as u64).ok()? {
            if found || section.kind() != object::SectionKind::ReadOnlyData || slice != bytes
                || section.file_range()?.0.checked_add(address.checked_sub(section.address())?)? != offset { return None }
            found = true;
        }
    }
    found.then_some(offset)
}
