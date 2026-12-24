//! Shared bounds-checked binary format readers for ELF, Mach-O/Fat Mach-O, and PE/COFF.

use std::borrow::Cow;
#[cfg(unix)]
use std::fs;
#[cfg(unix)]
use std::io::{Read, Seek, SeekFrom};

pub const MACHO_MAGIC_32: u32 = 0xfeed_face;
pub const MACHO_MAGIC_64: u32 = 0xfeed_facf;
pub const FAT_MAGIC_32: u32 = 0xcafe_babe;
pub const FAT_MAGIC_64: u32 = 0xcafe_babf;

pub fn out_of_range() -> String { "offset out of range (malformed file)".to_string() }
pub fn add(a: u64, b: u64) -> Result<u64, String> { a.checked_add(b).ok_or_else(out_of_range) }
pub fn mul(a: u64, b: u64) -> Result<u64, String> { a.checked_mul(b).ok_or_else(out_of_range) }

#[derive(Clone, Copy)]
pub struct Reader<'a> {
    pub d: &'a [u8],
    pub be: bool,
}

impl<'a> Reader<'a> {
    pub fn bytes(&self, off: u64, len: u64) -> Result<&'a [u8], String> {
        let end = add(off, len)?;
        usize::try_from(off)
            .ok()
            .zip(usize::try_from(end).ok())
            .and_then(|(s, e)| self.d.get(s..e))
            .ok_or_else(|| format!("truncated file (needs {end} bytes, has {})", self.d.len()))
    }

    pub fn sub(&self, off: u64, len: u64) -> Result<Reader<'a>, String> { Ok(Reader { d: self.bytes(off, len)?, be: self.be }) }
    pub fn u8(&self, off: u64) -> Result<u8, String> { Ok(self.bytes(off, 1)?[0]) }
    pub fn u16(&self, off: u64) -> Result<u16, String> {
        let b = self.bytes(off, 2)?.try_into().unwrap();
        Ok(if self.be { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) })
    }
    pub fn u32(&self, off: u64) -> Result<u32, String> {
        let b = self.bytes(off, 4)?.try_into().unwrap();
        Ok(if self.be { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) })
    }
    pub fn u64(&self, off: u64) -> Result<u64, String> {
        let b = self.bytes(off, 8)?.try_into().unwrap();
        Ok(if self.be { u64::from_be_bytes(b) } else { u64::from_le_bytes(b) })
    }
    pub fn strtab(&self, off: u64, len: u64) -> StrTab<'a> { StrTab(self.bytes(off, len).unwrap_or_default()) }
}

#[derive(Clone, Copy, Default)]
pub struct StrTab<'a>(pub &'a [u8]);

impl<'a> StrTab<'a> {
    fn slice(&self, off: u64) -> Option<&'a [u8]> {
        let rest = usize::try_from(off).ok().and_then(|o| self.0.get(o..))?;
        Some(&rest[..memchr::memchr(0, rest).unwrap_or(rest.len())])
    }
    pub fn get(&self, off: u64) -> Cow<'a, str> { self.slice(off).map_or(Cow::Borrowed(""), String::from_utf8_lossy) }
    pub fn get_str(&self, off: u64) -> Option<&'a str> { std::str::from_utf8(self.slice(off)?).ok() }
}

pub fn cstr_at(buf: &[u8], off: usize) -> Option<&str> { StrTab(buf).get_str(off as u64) }

pub fn is_valid_dylib_magic(magic: [u8; 4], apple: bool) -> bool {
    if apple {
        [u32::from_le_bytes(magic), u32::from_be_bytes(magic)]
            .iter()
            .any(|&m| matches!(m, MACHO_MAGIC_64 | MACHO_MAGIC_32 | FAT_MAGIC_32 | FAT_MAGIC_64))
    } else {
        magic == *b"\x7fELF"
    }
}

// ------------------------------------------------------------------- ELF

pub struct ElfHeader {
    pub is64: bool,
    pub be: bool,
    pub machine: u16,
    pub phoff: u64,
    pub phentsize: u64,
    pub phnum: u64,
    pub shoff: u64,
    pub shentsize: u64,
    pub shnum: u64,
    pub shstrndx: u64,
}

pub struct ElfSh {
    pub name: u32,
    pub ty: u32,
    pub flags: u64,
    pub offset: u64,
    pub size: u64,
    pub link: u32,
    pub entsize: u64,
}

pub struct ElfPh {
    pub ty: u32,
    pub offset: u64,
    pub vaddr: u64,
    pub filesz: u64,
}

pub fn parse_elf_header(data: &[u8]) -> Result<ElfHeader, String> {
    if !data.starts_with(b"\x7fELF") {
        return Err("not an ELF file".into());
    }
    let is64 = match data.get(4) {
        Some(1) => false,
        Some(2) => true,
        None => return Err("truncated ELF header".into()),
        _ => return Err("ELF: unknown class".into()),
    };
    let be = match data.get(5) {
        Some(1) => false,
        Some(2) => true,
        _ => return Err("ELF: unknown byte order".into()),
    };
    let r = Reader { d: data, be };
    let machine = r.u16(18)?;
    let (phoff, shoff, phentsize, phnum, shentsize, shnum, shstrndx) = if is64 {
        (r.u64(0x20)?, r.u64(0x28)?, r.u16(0x36)? as u64, r.u16(0x38)? as u64, r.u16(0x3a)? as u64, r.u16(0x3c)? as u64, r.u16(0x3e)? as u64)
    } else {
        (r.u32(0x1c)? as u64, r.u32(0x20)? as u64, r.u16(0x2a)? as u64, r.u16(0x2c)? as u64, r.u16(0x2e)? as u64, r.u16(0x30)? as u64, r.u16(0x32)? as u64)
    };
    Ok(ElfHeader { is64, be, machine, phoff, phentsize, phnum, shoff, shentsize, shnum, shstrndx })
}

pub fn parse_elf_sh(r: Reader<'_>, is64: bool) -> Result<ElfSh, String> {
    Ok(if is64 {
        ElfSh { name: r.u32(0)?, ty: r.u32(4)?, flags: r.u64(8)?, offset: r.u64(0x18)?, size: r.u64(0x20)?, link: r.u32(0x28)?, entsize: r.u64(0x38)? }
    } else {
        ElfSh { name: r.u32(0)?, ty: r.u32(4)?, flags: r.u32(8)? as u64, offset: r.u32(0x10)? as u64, size: r.u32(0x14)? as u64, link: r.u32(0x18)?, entsize: r.u32(0x24)? as u64 }
    })
}

pub fn parse_elf_ph(r: Reader<'_>, is64: bool) -> Result<ElfPh, String> {
    Ok(if is64 {
        ElfPh { ty: r.u32(0)?, offset: r.u64(0x08)?, vaddr: r.u64(0x10)?, filesz: r.u64(0x20)? }
    } else {
        ElfPh { ty: r.u32(0)?, offset: r.u32(0x04)? as u64, vaddr: r.u32(0x08)? as u64, filesz: r.u32(0x10)? as u64 }
    })
}

pub fn elf_section_header(r: Reader<'_>, hdr: &ElfHeader, i: u64) -> Result<ElfSh, String> {
    parse_elf_sh(r.sub(add(hdr.shoff, mul(i, hdr.shentsize)?)?, hdr.shentsize)?, hdr.is64)
}

pub fn resolve_elf_sections(r: Reader<'_>, hdr: &mut ElfHeader) -> Result<(), String> {
    if hdr.shoff == 0 {
        return Err("ELF: no section headers".into());
    }
    if hdr.shentsize < if hdr.is64 { 0x40 } else { 0x28 } {
        return Err("ELF: bad section header size".into());
    }
    if hdr.shnum == 0 {
        hdr.shnum = elf_section_header(r, hdr, 0)?.size;
    }
    if hdr.shstrndx == 0xffff {
        hdr.shstrndx = elf_section_header(r, hdr, 0)?.link as u64;
    }
    Ok(())
}

fn elf_vaddr_to_offset(loads: &[(u64, u64, u64)], vaddr: u64) -> Option<(u64, u64)> {
    loads.iter().find_map(|&(seg_vaddr, seg_off, seg_filesz)| {
        let rel = vaddr.checked_sub(seg_vaddr)?;
        (rel < seg_filesz).then(|| seg_off.checked_add(rel).map(|off| (off, seg_filesz - rel))).flatten()
    })
}

/// `DT_NEEDED` entries of a 64-bit little-endian ELF shared object.
pub fn elf_needed(data: &[u8]) -> Option<Vec<&str>> {
    let hdr = parse_elf_header(data).ok()?;
    if !hdr.is64 || hdr.be || hdr.phentsize < 0x38 {
        return None;
    }
    let r = Reader { d: data, be: false };
    let (mut loads, mut dynamic) = (Vec::new(), None);
    for i in 0..hdr.phnum {
        let ph = parse_elf_ph(r.sub(add(hdr.phoff, mul(i, hdr.phentsize).ok()?).ok()?, hdr.phentsize).ok()?, true).ok()?;
        match ph.ty {
            1 => loads.push((ph.vaddr, ph.offset, ph.filesz)),
            2 => dynamic = Some((ph.offset, ph.filesz)),
            _ => {}
        }
    }
    let (dyn_offset, dyn_size) = dynamic?;
    let dyn_r = r.sub(dyn_offset, dyn_size).ok()?;
    let (mut needed, mut strtab, mut strsz, mut off) = (Vec::new(), None, None, 0u64);
    while off + 16 <= dyn_size {
        match (dyn_r.u64(off).ok()?, dyn_r.u64(off + 8).ok()?) {
            (0, _) => break,
            (1, name) => needed.push(name),
            (5, addr) => strtab = Some(addr),
            (10, sz) => strsz = Some(sz),
            _ => {}
        }
        off += 16;
    }
    let strtab_off = usize::try_from(elf_vaddr_to_offset(&loads, strtab?)?.0).ok()?;
    let strtab_slice = match strsz {
        Some(sz) => data.get(strtab_off..strtab_off.checked_add(usize::try_from(sz).ok()?)?)?,
        None => data.get(strtab_off..)?,
    };
    needed
        .into_iter()
        .map(|name| {
            let rest = strtab_slice.get(usize::try_from(name).ok()?..)?;
            std::str::from_utf8(&rest[..memchr::memchr(0, rest)?]).ok()
        })
        .collect()
}

// ---------------------------------------------------------------- Mach-O

pub fn host_macho_cpu() -> Option<u32> {
    if cfg!(target_arch = "aarch64") {
        Some(0x0100_000c)
    } else if cfg!(target_arch = "x86_64") {
        Some(0x0100_0007)
    } else {
        None
    }
}

pub struct FatArch {
    pub cpu: u32,
    pub offset: u64,
    pub size: u64,
}

pub fn parse_fat_macho(data: &[u8]) -> Result<Vec<FatArch>, String> {
    let r = Reader { d: data, be: true };
    let wide = match r.u32(0)? {
        FAT_MAGIC_32 => false,
        FAT_MAGIC_64 => true,
        _ => return Err("Mach-O: bad fat magic".into()),
    };
    let (n, entry) = (r.u32(4)?.min(64) as u64, if wide { 32 } else { 20 });
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..n {
        let a = r.sub(8 + i * entry, entry)?;
        let (offset, size) = if wide { (a.u64(8)?, a.u64(16)?) } else { (a.u32(8)? as u64, a.u32(12)? as u64) };
        out.push(FatArch { cpu: a.u32(0)?, offset, size });
    }
    Ok(out)
}

pub struct MachoHeader {
    pub is64: bool,
    pub be: bool,
    pub cpu: u32,
    pub filetype: u32,
    pub ncmds: u32,
    pub sizeofcmds: u64,
    pub header_size: u64,
}

pub fn parse_macho_header(data: &[u8]) -> Result<MachoHeader, String> {
    if data.len() < 4 {
        return Err("Mach-O: truncated header".into());
    }
    let (is64, be) = match [data[0], data[1], data[2], data[3]] {
        [0xfe, 0xed, 0xfa, 0xce] => (false, true),
        [0xce, 0xfa, 0xed, 0xfe] => (false, false),
        [0xfe, 0xed, 0xfa, 0xcf] => (true, true),
        [0xcf, 0xfa, 0xed, 0xfe] => (true, false),
        _ => return Err("Mach-O: bad magic".into()),
    };
    let header_size = if is64 { 32 } else { 28 };
    if data.len() < header_size as usize {
        return Err("Mach-O: truncated header".into());
    }
    let r = Reader { d: data, be };
    Ok(MachoHeader { is64, be, cpu: r.u32(4)?, filetype: r.u32(12)?, ncmds: r.u32(16)?, sizeofcmds: r.u32(20)? as u64, header_size })
}

pub struct MachoSymtab {
    pub symoff: u64,
    pub nsyms: u64,
    pub stroff: u64,
    pub strsize: u64,
}

pub fn parse_macho_symtab(c: Reader<'_>) -> Result<MachoSymtab, String> {
    Ok(MachoSymtab { symoff: c.u32(8)? as u64, nsyms: c.u32(12)? as u64, stroff: c.u32(16)? as u64, strsize: c.u32(20)? as u64 })
}

pub fn for_each_macho_cmd<'a>(cmds: Reader<'a>, ncmds: u32, mut f: impl FnMut(u32, Reader<'a>) -> Result<bool, String>) -> Result<(), String> {
    let mut off = 0u64;
    for _ in 0..ncmds {
        let cmd = cmds.u32(off)?;
        let size = cmds.u32(add(off, 4)?)? as u64;
        if size < 8 {
            return Err("Mach-O: bad load command".into());
        }
        if !f(cmd, cmds.sub(off, size)?)? {
            break;
        }
        off = add(off, size)?;
    }
    Ok(())
}

// ------------------------------------------------------------------ PE

pub struct PeHeader {
    pub is64: bool,
    pub coff_off: u64,
    pub num_sections: u64,
    pub symtab_off: u64,
    pub num_syms: u64,
    pub opt_off: u64,
    pub opt_size: u64,
    pub sec_off: u64,
}

pub fn parse_pe_header(data: &[u8]) -> Result<PeHeader, String> {
    let r = Reader { d: data, be: false };
    let lfanew = r.u32(0x3c)? as u64;
    if r.bytes(lfanew, 4)? != b"PE\0\0" {
        return Err("PE: missing signature".into());
    }
    let coff_off = add(lfanew, 4)?;
    let (num_sections, symtab_off, num_syms, opt_size) =
        (r.u16(add(coff_off, 2)?)? as u64, r.u32(add(coff_off, 8)?)? as u64, r.u32(add(coff_off, 12)?)? as u64, r.u16(add(coff_off, 16)?)? as u64);
    let opt_off = add(coff_off, 20)?;
    let sec_off = add(opt_off, opt_size)?;
    let is64 = opt_size >= 2 && r.u16(opt_off)? == 0x20b;
    Ok(PeHeader { is64, coff_off, num_sections, symtab_off, num_syms, opt_off, opt_size, sec_off })
}

// ----------------------------------------------- File-backed dynamic deps (Unix)

#[cfg(unix)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BinaryFormat {
    Elf,
    MachO,
}

#[cfg(unix)]
pub struct NeededLib {
    pub name: String,
    pub weak: bool,
}

#[cfg(unix)]
pub struct DynamicDeps {
    pub format: BinaryFormat,
    pub needed: Vec<NeededLib>,
    pub rpaths: Vec<String>,
    pub runpaths: Vec<String>,
}

#[cfg(unix)]
fn empty_deps(format: BinaryFormat) -> DynamicDeps {
    DynamicDeps { format, needed: Vec::new(), rpaths: Vec::new(), runpaths: Vec::new() }
}

#[cfg(unix)]
fn read_up_to(file: &mut fs::File, max_len: usize) -> Option<Vec<u8>> {
    let mut buf = Vec::with_capacity(max_len.min(4096));
    let mut chunk = [0u8; 4096];
    while buf.len() < max_len {
        let to_read = (max_len - buf.len()).min(chunk.len());
        let n = file.read(&mut chunk[..to_read]).ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    Some(buf)
}

#[cfg(unix)]
fn read_cstr_at(file: &mut fs::File, base_off: u64, max_strsz: u64, str_off: u64) -> Option<String> {
    if str_off >= max_strsz {
        return None;
    }
    file.seek(SeekFrom::Start(base_off.checked_add(str_off)?)).ok()?;
    let limit = usize::try_from((max_strsz - str_off).min(4096)).ok()?;
    let (mut out, mut chunk) = (Vec::new(), [0u8; 256]);
    while out.len() < limit {
        let to_read = (limit - out.len()).min(chunk.len());
        let n = file.read(&mut chunk[..to_read]).ok()?;
        if n == 0 {
            break;
        }
        if let Some(nul) = memchr::memchr(0, &chunk[..n]) {
            out.extend_from_slice(&chunk[..nul]);
            let s = std::str::from_utf8(&out).ok()?;
            return (!s.is_empty()).then(|| s.to_string());
        }
        out.extend_from_slice(&chunk[..n]);
    }
    None
}

#[cfg(unix)]
pub fn parse_dynamic_deps(file: &mut fs::File) -> Option<DynamicDeps> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).ok()?;
    match magic {
        [0x7f, b'E', b'L', b'F'] => parse_elf_deps_file(file),
        [0xca, 0xfe, 0xba, 0xbe] | [0xca, 0xfe, 0xba, 0xbf] => parse_fat_macho_deps_file(file, magic),
        [0xfe, 0xed, 0xfa, 0xce] | [0xce, 0xfa, 0xed, 0xfe] | [0xfe, 0xed, 0xfa, 0xcf] | [0xcf, 0xfa, 0xed, 0xfe] => parse_thin_macho_deps_file(file, 0),
        _ => None,
    }
}

#[cfg(unix)]
fn parse_elf_deps_file(file: &mut fs::File) -> Option<DynamicDeps> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut hdr_buf = [0u8; 64];
    file.read_exact(&mut hdr_buf[..52]).ok()?;
    let hdr_len = if hdr_buf[4] == 2 {
        file.read_exact(&mut hdr_buf[52..64]).ok()?;
        64
    } else {
        52
    };
    let hdr = parse_elf_header(&hdr_buf[..hdr_len]).ok()?;
    let (phnum, phentsize) = (usize::try_from(hdr.phnum).ok()?, usize::try_from(hdr.phentsize).ok()?);
    let (shnum, shentsize) = (usize::try_from(hdr.shnum).ok()?, usize::try_from(hdr.shentsize).ok()?);
    let (mut loads, mut dyn_seg) = (Vec::new(), None);
    let min_phent = if hdr.is64 { 56 } else { 32 };
    if hdr.phoff > 0 && phnum > 0 {
        if phnum > 1024 || phentsize < min_phent || phentsize > 1024 {
            return None;
        }
        let mut ph_bytes = vec![0u8; phnum.checked_mul(phentsize)?];
        file.seek(SeekFrom::Start(hdr.phoff)).ok()?;
        file.read_exact(&mut ph_bytes).ok()?;
        for chunk in ph_bytes.chunks_exact(phentsize) {
            let ph = parse_elf_ph(Reader { d: chunk, be: hdr.be }, hdr.is64).ok()?;
            match ph.ty {
                1 => loads.push((ph.vaddr, ph.offset, ph.filesz)),
                2 => dyn_seg = Some((ph.offset, ph.filesz)),
                _ => {}
            }
        }
    }
    let Some((dyn_offset, dyn_filesz)) = dyn_seg else { return Some(empty_deps(BinaryFormat::Elf)) };
    let entry_size = if hdr.is64 { 16 } else { 8 };
    file.seek(SeekFrom::Start(dyn_offset)).ok()?;
    let dyn_bytes = read_up_to(file, usize::try_from(dyn_filesz.min(1024 * 1024)).ok()?)?;
    let (mut needed_offs, mut rpath_offs, mut runpath_offs) = (Vec::new(), Vec::new(), Vec::new());
    let (mut strtab_vaddr, mut strsz) = (None, None);
    for chunk in dyn_bytes.chunks_exact(entry_size) {
        let dr = Reader { d: chunk, be: hdr.be };
        let (tag, val) = if hdr.is64 { (dr.u64(0).ok()?, dr.u64(8).ok()?) } else { (dr.u32(0).ok()? as u64, dr.u32(4).ok()? as u64) };
        match tag {
            0 => break,
            1 => needed_offs.push(val),
            5 => strtab_vaddr = Some(val),
            10 => strsz = Some(val),
            15 => rpath_offs.push(val),
            29 => runpath_offs.push(val),
            _ => {}
        }
    }
    if needed_offs.is_empty() {
        return Some(empty_deps(BinaryFormat::Elf));
    }
    let mut strtab_loc = strtab_vaddr
        .and_then(|va| elf_vaddr_to_offset(&loads, va))
        .map(|(off, avail)| (off, strsz.map_or(avail, |s| s.min(avail))));
    let min_shent = if hdr.is64 { 64 } else { 40 };
    if strtab_loc.is_none()
        && hdr.shoff > 0
        && (1..=4096).contains(&shnum)
        && (min_shent..=1024).contains(&shentsize)
        && let Some(sh_len) = shnum.checked_mul(shentsize)
        && file.seek(SeekFrom::Start(hdr.shoff)).is_ok()
    {
        let mut sh_bytes = vec![0u8; sh_len];
        if file.read_exact(&mut sh_bytes).is_ok() {
            for chunk in sh_bytes.chunks_exact(shentsize) {
                if let Ok(sh) = parse_elf_sh(Reader { d: chunk, be: hdr.be }, hdr.is64)
                    && sh.ty == 6
                    && (sh.link as usize) < shnum
                {
                    let link_slice = &sh_bytes[sh.link as usize * shentsize..(sh.link as usize + 1) * shentsize];
                    if let Ok(str_sh) = parse_elf_sh(Reader { d: link_slice, be: hdr.be }, hdr.is64) {
                        strtab_loc = Some((str_sh.offset, strsz.map_or(str_sh.size, |s| s.min(str_sh.size))));
                    }
                    break;
                }
            }
        }
    }
    let (strtab_off, max_strsz) = strtab_loc?;
    let needed = needed_offs.into_iter().filter_map(|o| read_cstr_at(file, strtab_off, max_strsz, o).map(|name| NeededLib { name, weak: false })).collect();
    let split_paths = |file: &mut fs::File, offs: Vec<u64>| {
        offs.into_iter()
            .filter_map(|o| read_cstr_at(file, strtab_off, max_strsz, o))
            .flat_map(|raw| raw.split(':').filter(|s| !s.is_empty()).map(str::to_string).collect::<Vec<_>>())
            .collect()
    };
    let rpaths = split_paths(file, rpath_offs);
    let runpaths = split_paths(file, runpath_offs);
    Some(DynamicDeps { format: BinaryFormat::Elf, needed, rpaths, runpaths })
}

#[cfg(unix)]
fn parse_fat_macho_deps_file(file: &mut fs::File, magic: [u8; 4]) -> Option<DynamicDeps> {
    let entry_size = if magic[3] == 0xbf { 32 } else { 20 };
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut hdr = [0u8; 8];
    file.read_exact(&mut hdr).ok()?;
    let nfat = usize::try_from(u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]])).ok()?;
    if nfat == 0 || nfat > 32 {
        return None;
    }
    let mut buf = vec![0u8; 8 + nfat.checked_mul(entry_size)?];
    buf[..8].copy_from_slice(&hdr);
    file.read_exact(&mut buf[8..]).ok()?;
    let slices = parse_fat_macho(&buf).ok()?;
    if let Some(target) = host_macho_cpu()
        && let Some(arch) = slices.iter().find(|a| a.cpu == target)
    {
        return parse_thin_macho_deps_file(file, arch.offset);
    }
    let (mut merged, mut parsed_any) = (empty_deps(BinaryFormat::MachO), false);
    for arch in &slices {
        if let Some(deps) = parse_thin_macho_deps_file(file, arch.offset) {
            parsed_any = true;
            merged.needed.extend(deps.needed);
            merged.rpaths.extend(deps.rpaths);
        }
    }
    parsed_any.then_some(merged)
}

#[cfg(unix)]
fn parse_thin_macho_deps_file(file: &mut fs::File, slice_offset: u64) -> Option<DynamicDeps> {
    file.seek(SeekFrom::Start(slice_offset)).ok()?;
    let mut hdr_buf = [0u8; 32];
    file.read_exact(&mut hdr_buf[..28]).ok()?;
    let hdr_len = if matches!([hdr_buf[0], hdr_buf[1], hdr_buf[2], hdr_buf[3]], [0xfe, 0xed, 0xfa, 0xcf] | [0xcf, 0xfa, 0xed, 0xfe]) {
        file.read_exact(&mut hdr_buf[28..32]).ok()?;
        32
    } else {
        28
    };
    let hdr = parse_macho_header(&hdr_buf[..hdr_len]).ok()?;
    if hdr.ncmds > 4096 || hdr.sizeofcmds > 4 * 1024 * 1024 {
        return None;
    }
    file.seek(SeekFrom::Start(slice_offset.checked_add(hdr.header_size)?)).ok()?;
    let mut cmds = vec![0u8; hdr.sizeofcmds as usize];
    file.read_exact(&mut cmds).ok()?;
    let (mut needed, mut rpaths) = (Vec::new(), Vec::new());
    let _ = for_each_macho_cmd(Reader { d: &cmds, be: hdr.be }, hdr.ncmds, |cmd, c| {
        let min_off = match cmd {
            0x0000_000c | 0x8000_001f | 0x0000_0020 | 0x8000_0023 | 0x8000_0018 => 24,
            0x8000_001c => 12,
            _ => return Ok(true),
        };
        if c.d.len() >= min_off {
            let str_off = c.u32(8)? as usize;
            if str_off >= min_off
                && let Some(s) = cstr_at(c.d, str_off)
                && !s.is_empty()
            {
                if cmd == 0x8000_001c {
                    rpaths.push(s.to_string());
                } else {
                    needed.push(NeededLib { name: s.to_string(), weak: cmd == 0x8000_0018 });
                }
            }
        }
        Ok(true)
    });
    Some(DynamicDeps { format: BinaryFormat::MachO, needed, rpaths, runpaths: Vec::new() })
}
