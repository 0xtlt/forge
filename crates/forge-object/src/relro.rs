//! Coalesce the last two load segments of a page-separated ELF PIE.
//!
//! LLD can save space by mapping one file page twice: the end of RELRO
//! and the start of writable data. Paying one page of disk space instead
//! saves an extra mapping on each launch. Keep the virtual addresses,
//! TLS image, GNU_RELRO extent and its page boundary exactly as linked.

use object::LittleEndian as LE;
use object::elf::*;
use object::pod::{bytes_of, bytes_of_slice};
use object::read::elf::FileHeader as _;

const PAGE: u64 = 4096;
const RW: u32 = PF_R | PF_W;
type Header = FileHeader64<LE>;
type Segment = ProgramHeader64<LE>;
type Section = SectionHeader64<LE>;

/// Optionally trade one file page for one fewer PT_LOAD in a freshly
/// linked, stripped Linux x86-64 PIE. Call before publishing or signing
/// the executable. Nonstandard layouts and build IDs are left alone.
pub fn coalesce_elf_relro(input: &[u8]) -> Option<Vec<u8>> {
    let mut hdr = *Header::parse(input).ok()?;
    if hdr.e_type.get(LE) != ET_DYN || hdr.e_machine.get(LE) != EM_X86_64
        || hdr.e_version.get(LE) != u32::from(EV_CURRENT)
        || usize::from(hdr.e_ehsize.get(LE)) != size_of::<Header>()
        || hdr.e_phoff.get(LE) != size_of::<Header>() as u64
        || !(5..=64).contains(&hdr.e_phnum.get(LE))
    {
        return None;
    }
    let mut ph: Vec<Segment> = hdr.program_headers(LE, input).ok()?.to_vec();
    let mut loads = ph.iter().enumerate().filter(|(_, p)| p.p_type.get(LE) == PT_LOAD);
    let (_, ro) = loads.next()?;
    let (_, text) = loads.next()?;
    let (a, first) = loads.next()?;
    let (b, last) = loads.next()?;
    if loads.next().is_some() || ro.p_flags.get(LE) != PF_R || ro.p_offset.get(LE) != 0
        || ro.p_filesz.get(LE) < (size_of::<Header>() + size_of_val(ph.as_slice())) as u64
        || text.p_flags.get(LE) != PF_R | PF_X || first.p_flags.get(LE) != RW || last.p_flags.get(LE) != RW
        || !ph.iter().any(|p| p.p_type.get(LE) == PT_INTERP)
    {
        return None;
    }
    // Require the separated layout up to RELRO. The only change in bias
    // must be the one-page displacement of the final writable segment.
    let split = last.p_offset.get(LE);
    let rel_end = first.p_vaddr.get(LE).checked_add(first.p_memsz.get(LE))?;
    if !rel_end.is_multiple_of(PAGE) || last.p_vaddr.get(LE) / PAGE != rel_end / PAGE
        || split.checked_add(PAGE)? != last.p_vaddr.get(LE)
        || first.p_offset.get(LE).checked_add(first.p_filesz.get(LE))? != split
        || last.p_filesz.get(LE) == 0
    {
        return None;
    }
    let mut end = 0;
    for p in [ro, text, first, last] {
        let start = p.p_vaddr.get(LE);
        if p.p_align.get(LE) != PAGE || start != p.p_paddr.get(LE)
            || start / PAGE < end || p.p_filesz.get(LE) > p.p_memsz.get(LE)
            || start != last.p_vaddr.get(LE) && (!start.is_multiple_of(PAGE) || start != p.p_offset.get(LE))
        {
            return None;
        }
        end = start.checked_add(p.p_memsz.get(LE))?.div_ceil(PAGE);
    }
    let mut protected = ph.iter().filter(|p| p.p_type.get(LE) == PT_GNU_RELRO);
    let rel = protected.next()?;
    if protected.next().is_some() || rel.p_offset != first.p_offset || rel.p_vaddr != first.p_vaddr
        || rel.p_filesz != first.p_filesz || rel.p_memsz != first.p_memsz
    {
        return None;
    }
    for (index, p) in ph.iter().enumerate() {
        if index != b && p.p_offset.get(LE).checked_add(p.p_filesz.get(LE))? > split {
            return None;
        }
    }

    let shoff = hdr.e_shoff.get(LE);
    let sections = hdr.sections(LE, input).ok()?;
    if sections.is_empty() || sections.len() != usize::from(hdr.e_shnum.get(LE))
        || shoff.checked_add((sections.len() * size_of::<Section>()) as u64)? != input.len() as u64
        || split.checked_add(last.p_filesz.get(LE))? > shoff
    {
        return None;
    }
    let mut sh: Vec<_> = sections.iter().copied().collect();
    for s in &mut sh {
        let offset = s.sh_offset.get(LE);
        let kind = s.sh_type.get(LE);
        let addr = s.sh_addr.get(LE);
        if kind == SHT_SYMTAB || (kind == SHT_NOTE
            && !matches!(sections.section_name(LE, s).ok()?, b".note.ABI-tag" | b".note.gnu.property"))
        {
            return None;
        }
        if kind != SHT_NOBITS {
            let end = offset.checked_add(s.sh_size.get(LE))?;
            if end > shoff || (offset < split && end > split) {
                return None;
            }
        }
        // The zero-filled tail of RELRO and .data share a file offset.
        // Leave the former anchored to the end of the original segment.
        if offset >= split {
            if s.sh_flags.get(LE) & u64::from(SHF_ALLOC) != 0 && addr < last.p_vaddr.get(LE) {
                if kind != SHT_NOBITS || offset != split || addr.checked_add(s.sh_size.get(LE))? > rel_end {
                    return None;
                }
                continue;
            }
            if !PAGE.is_multiple_of(s.sh_addralign.get(LE).max(1)) {
                return None;
            }
            s.sh_offset.set(LE, offset.checked_add(PAGE)?);
        }
    }
    let distance = last.p_vaddr.get(LE).checked_sub(first.p_vaddr.get(LE))?;
    let filesz = distance.checked_add(last.p_filesz.get(LE))?;
    let memsz = distance.checked_add(last.p_memsz.get(LE))?;
    ph[a].p_filesz.set(LE, filesz);
    ph[a].p_memsz.set(LE, memsz);
    // Keep every other program header in place, including PT_PHDR.
    object::pod::bytes_of_mut(&mut ph[b]).fill(0);
    hdr.e_shoff.set(LE, shoff.checked_add(PAGE)?);
    let mut out = Vec::new();
    out.try_reserve_exact(input.len().checked_add(PAGE as usize)?).ok()?;
    out.extend_from_slice(bytes_of(&hdr));
    out.extend_from_slice(bytes_of_slice(&ph));
    let split = usize::try_from(split).ok()?;
    out.extend_from_slice(input.get(out.len()..split)?);
    out.resize(split + PAGE as usize, 0);
    out.extend_from_slice(input.get(split..shoff as usize)?);
    out.extend_from_slice(bytes_of_slice(&sh));
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use object::pod::{from_bytes_mut, slice_from_bytes_mut};

    const CUT: usize = 0x2210;
    const SH: usize = CUT + 64;

    fn segments(file: &mut [u8]) -> &mut [Segment] {
        slice_from_bytes_mut(&mut file[size_of::<Header>()..], 6).unwrap().0
    }

    fn sections(file: &mut [u8]) -> &mut [Section] {
        slice_from_bytes_mut(&mut file[SH..], 5).unwrap().0
    }

    fn fixture() -> Vec<u8> {
        let mut file = vec![0; SH + 5 * size_of::<Section>()];
        let h = from_bytes_mut::<Header>(&mut file).unwrap().0;
        h.e_ident.magic = ELFMAG;
        h.e_ident.class = ELFCLASS64;
        h.e_ident.data = ELFDATA2LSB;
        h.e_ident.version = EV_CURRENT;
        h.e_machine.set(LE, EM_X86_64);
        h.e_version.set(LE, EV_CURRENT.into());
        h.e_type.set(LE, ET_DYN);
        h.e_ehsize.set(LE, size_of::<Header>() as u16);
        h.e_phoff.set(LE, size_of::<Header>() as u64);
        h.e_phentsize.set(LE, size_of::<Segment>() as u16);
        h.e_phnum.set(LE, 6);
        h.e_shoff.set(LE, SH as u64);
        h.e_shentsize.set(LE, size_of::<Section>() as u16);
        h.e_shnum.set(LE, 5);
        h.e_shstrndx.set(LE, 1);
        for (p, (kind, flags, offset, addr, size, mem)) in segments(&mut file).iter_mut().zip([
            (PT_INTERP, PF_R, 0x200, 0x200, 16, 16),
            (PT_LOAD, PF_R, 0, 0, 0x800, 0x800),
            (PT_LOAD, PF_R | PF_X, 0x1000, 0x1000, 0x800, 0x800),
            (PT_LOAD, RW, 0x2000, 0x2000, 0x210, PAGE),
            (PT_LOAD, RW, CUT as u64, 0x3210, 16, 80),
            (PT_GNU_RELRO, PF_R, 0x2000, 0x2000, 0x210, PAGE),
        ]) {
            p.p_type.set(LE, kind);
            p.p_flags.set(LE, flags);
            p.p_offset.set(LE, offset);
            p.p_vaddr.set(LE, addr);
            p.p_paddr.set(LE, addr);
            p.p_filesz.set(LE, size);
            p.p_memsz.set(LE, mem);
            p.p_align.set(LE, PAGE);
        }
        let sh = sections(&mut file);
        sh[1].sh_type.set(LE, SHT_STRTAB);
        sh[1].sh_offset.set(LE, (CUT + 16) as u64);
        sh[1].sh_size.set(LE, 32);
        for (s, (kind, addr, size, offset)) in sh[2..].iter_mut().zip([
            (SHT_NOBITS, 0x2210, 0xdf0, CUT),
            (SHT_PROGBITS, 0x3210, 16, CUT),
            (SHT_NOBITS, 0x3220, 64, CUT + 16),
        ]) {
            s.sh_type.set(LE, kind);
            s.sh_flags.set(LE, u64::from(SHF_ALLOC | SHF_WRITE));
            s.sh_addr.set(LE, addr);
            s.sh_size.set(LE, size);
            s.sh_offset.set(LE, offset as u64);
        }
        file[0x2000..CUT].fill(42);
        file[CUT..CUT + 16].fill(99);
        file
    }

    #[test]
    fn one_load_preserves_both_images_and_the_protection_boundary() {
        let mut file = fixture();
        let mut out = coalesce_elf_relro(&file).unwrap();
        assert_eq!(out.len(), file.len() + PAGE as usize);
        assert!(coalesce_elf_relro(&out).is_none());
        let ph = segments(&mut out);
        let old = segments(&mut file);
        assert_eq!(bytes_of_slice(&ph[..3]), bytes_of_slice(&old[..3]));
        assert_eq!(bytes_of(&ph[5]), bytes_of(&old[5]));
        assert_eq!(ph[3].p_flags.get(LE), RW);
        assert_eq!(ph[3].p_filesz.get(LE), 0x1220);
        assert_eq!(ph[3].p_memsz.get(LE), 0x1260);
        assert_eq!(ph[4].p_type.get(LE), PT_NULL);
        assert_eq!(&out[0x2000..CUT], &file[0x2000..CUT]);
        assert!(out[CUT..0x3210].iter().all(|&b| b == 0));
        assert_eq!(&out[0x3210..0x3220], &file[CUT..CUT + 16]);
        let h = Header::parse(&*out).unwrap();
        let sh = h.sections(LE, &*out).unwrap();
        assert_eq!(sh.iter().map(|s| s.sh_offset.get(LE)).collect::<Vec<_>>(), [0, 0x3220, 0x2210, 0x3210, 0x3220]);
    }

    #[test]
    fn reject_other_formats_permissions_boundaries_and_partial_images() {
        let original = fixture();
        for len in [0, 4, 63, 64, CUT, SH, original.len() - 1] {
            assert!(coalesce_elf_relro(&original[..len]).is_none());
        }
        let changes: &[fn(&mut [u8])] = &[
            |v| v[4] = ELFCLASS32,
            |v| segments(v)[4].p_flags.set(LE, RW | PF_X),
            |v| segments(v)[4].p_vaddr.set(LE, 0x2210),
            |v| segments(v)[4].p_align.set(LE, PAGE * 2),
            |v| segments(v)[3].p_memsz.set(LE, PAGE - 1),
            |v| segments(v)[5].p_filesz.set(LE, 0),
            |v| segments(v)[5].p_type.set(LE, PT_NULL),
            |v| segments(v)[0].p_offset.set(LE, u64::MAX),
            |v| sections(v)[2].sh_type.set(LE, SHT_PROGBITS),
            |v| sections(v)[3].sh_offset.set(LE, CUT as u64 - 1),
            |v| sections(v)[3].sh_type.set(LE, SHT_NOTE),
            |v| sections(v)[3].sh_type.set(LE, SHT_SYMTAB),
        ];
        for (n, edit) in changes.iter().enumerate() {
            let mut file = original.clone();
            edit(&mut file);
            assert!(coalesce_elf_relro(&file).is_none(), "accepted change {n}");
        }
    }
}
