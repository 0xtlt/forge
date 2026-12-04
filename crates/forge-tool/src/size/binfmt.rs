//! Sections and symbols of ELF (32/64-bit), Mach-O (64-bit), PE/COFF and
//! WebAssembly files, read directly: what `forge size` measures.

use std::borrow::Cow;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectionKind {
    Code,
    ReadOnly,
    Data,
    Bss,
    Debug,
    Other,
}

impl SectionKind {
    pub fn name(self) -> &'static str {
        match self {
            SectionKind::Code => "code",
            SectionKind::ReadOnly => "rodata",
            SectionKind::Data => "data",
            SectionKind::Bss => "bss",
            SectionKind::Debug => "debug",
            SectionKind::Other => "other",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Section {
    pub name: String,
    pub size: u64,
    pub kind: SectionKind,
}

#[derive(Debug, Clone)]
pub struct Symbol {
    /// The name as stored (mangled).
    pub name: String,
    pub size: u64,
    /// Index into [`Binary::sections`].
    pub section: usize,
}

#[derive(Debug, Clone)]
pub struct Binary {
    /// `ELF 64-bit`, `Mach-O 64-bit`, `PE32+`, `COFF`, `WebAssembly`...
    pub format: String,
    pub arch: String,
    pub file_size: u64,
    pub sections: Vec<Section>,
    pub symbols: Vec<Symbol>,
    /// Why there are no symbols, when there are none.
    pub note: Option<String>,
}

pub fn parse(data: &[u8]) -> Result<Binary, String> {
    let mut bin = if data.starts_with(b"\x7fELF") {
        elf(data)
    } else if data.starts_with(b"\0asm") {
        wasm(data)
    } else if data.starts_with(b"MZ") {
        pe(data)
    } else if data.len() >= 4 && matches!(u32::from_le_bytes(data[..4].try_into().unwrap()), 0xfeed_facf | 0xfeed_face) {
        macho(data, 0)
    } else if data.len() >= 4 && matches!(u32::from_be_bytes(data[..4].try_into().unwrap()), 0xcafe_babe | 0xcafe_babf) {
        fat_macho(data)
    } else if data.len() >= 20 && coff_machine(u16::from_le_bytes([data[0], data[1]])).is_some() {
        coff(data, 0, false, "COFF object")
    } else {
        Err("not an ELF, Mach-O, PE/COFF or WebAssembly file".to_string())
    }?;
    bin.file_size = data.len() as u64;
    if bin.symbols.is_empty() && bin.note.is_none() {
        bin.note = Some("no symbol table (stripped?)".into());
    }
    Ok(bin)
}

/// Bounds-checked little/big-endian reads.
#[derive(Clone, Copy)]
struct Reader<'a> {
    d: &'a [u8],
    be: bool,
}

impl<'a> Reader<'a> {
    fn bytes(&self, off: u64, len: u64) -> Result<&'a [u8], String> {
        let end = off.checked_add(len).ok_or("truncated file")?;
        self.d.get(off as usize..end as usize).ok_or_else(|| format!("truncated file (needs {end} bytes, has {})", self.d.len()))
    }
    fn u8(&self, off: u64) -> Result<u8, String> {
        Ok(self.bytes(off, 1)?[0])
    }
    fn u16(&self, off: u64) -> Result<u16, String> {
        let b: [u8; 2] = self.bytes(off, 2)?.try_into().unwrap();
        Ok(if self.be { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) })
    }
    fn u32(&self, off: u64) -> Result<u32, String> {
        let b: [u8; 4] = self.bytes(off, 4)?.try_into().unwrap();
        Ok(if self.be { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) })
    }
    fn u64(&self, off: u64) -> Result<u64, String> {
        let b: [u8; 8] = self.bytes(off, 8)?.try_into().unwrap();
        Ok(if self.be { u64::from_be_bytes(b) } else { u64::from_le_bytes(b) })
    }
    /// A NUL-terminated string at `off` (empty when out of range).
    fn cstr(&self, off: u64) -> Cow<'a, str> {
        let Some(rest) = self.d.get(off as usize..) else { return Cow::Borrowed("") };
        let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
        String::from_utf8_lossy(&rest[..end])
    }
}

/// Symbols without a size of their own: each extends to the next symbol of
/// its section, or to the section's end. Aliases (same address) keep one
/// entry.
fn sizes_from_addresses(mut syms: Vec<(String, u64, usize)>, section_end: impl Fn(usize) -> Option<u64>) -> Vec<Symbol> {
    syms.sort_by_key(|s| (s.2, s.1, prefer(&s.0)));
    syms.dedup_by(|b, a| a.2 == b.2 && a.1 == b.1);
    let mut out = Vec::with_capacity(syms.len());
    for i in 0..syms.len() {
        let (name, addr, sec) = &syms[i];
        let end = match syms.get(i + 1) {
            Some(next) if next.2 == *sec => next.1,
            _ => match section_end(*sec) {
                Some(e) => e,
                None => continue,
            },
        };
        if end > *addr {
            out.push(Symbol { name: name.clone(), size: end - addr, section: *sec });
        }
    }
    out
}

/// Among aliases, the Rust name first, then any named one.
fn prefer(name: &str) -> u8 {
    if name.starts_with("_ZN") || name.starts_with("__ZN") || name.starts_with("_R") || name.starts_with("__R") {
        0
    } else if name.starts_with("ltmp") || name.starts_with(".L") || name.starts_with("l_") {
        2
    } else {
        1
    }
}

/// Symbols with a size of their own: aliases (same section and address)
/// keep one entry.
fn dedup_sized(mut syms: Vec<(String, u64, usize, u64)>) -> Vec<Symbol> {
    syms.sort_by_key(|s| (s.2, s.1, prefer(&s.0)));
    syms.dedup_by(|b, a| a.2 == b.2 && a.1 == b.1);
    syms.into_iter().filter(|s| s.3 > 0).map(|(name, _, section, size)| Symbol { name, size, section }).collect()
}

// ------------------------------------------------------------------- ELF

fn elf_machine(m: u16) -> String {
    match m {
        3 => "x86".into(),
        8 => "mips".into(),
        20 => "powerpc".into(),
        21 => "powerpc64".into(),
        40 => "arm".into(),
        62 => "x86_64".into(),
        183 => "aarch64".into(),
        243 => "riscv".into(),
        258 => "loongarch".into(),
        m => format!("machine {m}"),
    }
}

fn elf(data: &[u8]) -> Result<Binary, String> {
    let class = *data.get(4).ok_or("truncated ELF header")?;
    let be = match data.get(5) {
        Some(1) => false,
        Some(2) => true,
        _ => return Err("ELF: unknown byte order".into()),
    };
    let r = Reader { d: data, be };
    let is64 = match class {
        1 => false,
        2 => true,
        _ => return Err("ELF: unknown class".into()),
    };
    let machine = r.u16(18)?;
    let (shoff, shentsize, mut shnum, mut shstrndx) = if is64 {
        (r.u64(0x28)?, r.u16(0x3a)? as u64, r.u16(0x3c)? as u64, r.u16(0x3e)? as u64)
    } else {
        (r.u32(0x20)? as u64, r.u16(0x2e)? as u64, r.u16(0x30)? as u64, r.u16(0x32)? as u64)
    };
    if shoff == 0 {
        return Err("ELF: no section headers".into());
    }
    struct Sh {
        name: u32,
        ty: u32,
        flags: u64,
        offset: u64,
        size: u64,
        link: u32,
        entsize: u64,
    }
    let sh = |i: u64| -> Result<Sh, String> {
        let o = shoff + i * shentsize;
        Ok(if is64 {
            Sh { name: r.u32(o)?, ty: r.u32(o + 4)?, flags: r.u64(o + 8)?, offset: r.u64(o + 0x18)?, size: r.u64(o + 0x20)?, link: r.u32(o + 0x28)?, entsize: r.u64(o + 0x38)? }
        } else {
            Sh {
                name: r.u32(o)?,
                ty: r.u32(o + 4)?,
                flags: r.u32(o + 8)? as u64,
                offset: r.u32(o + 0x10)? as u64,
                size: r.u32(o + 0x14)? as u64,
                link: r.u32(o + 0x18)?,
                entsize: r.u32(o + 0x24)? as u64,
            }
        })
    };
    // Extended numbering: the real counts are in section header 0.
    if shnum == 0 {
        shnum = sh(0)?.size;
    }
    if shstrndx == 0xffff {
        shstrndx = sh(0)?.link as u64;
    }
    if shnum > 1 << 20 {
        return Err("ELF: too many sections".into());
    }
    let headers: Vec<Sh> = (0..shnum).map(sh).collect::<Result<_, _>>()?;
    let strtab_off = headers.get(shstrndx as usize).map_or(0, |s| s.offset);
    // Section indexes (ELF's) → ours; SHT_NULL is skipped.
    let mut map = vec![usize::MAX; headers.len()];
    let mut sections = Vec::new();
    for (i, h) in headers.iter().enumerate() {
        if h.ty == 0 {
            continue;
        }
        let name = r.cstr(strtab_off + h.name as u64).into_owned();
        const SHF_WRITE: u64 = 1;
        const SHF_ALLOC: u64 = 2;
        const SHF_EXECINSTR: u64 = 4;
        let kind = if name.starts_with(".debug") || name.starts_with(".zdebug") {
            SectionKind::Debug
        } else if h.ty == 8 {
            SectionKind::Bss
        } else if h.flags & SHF_EXECINSTR != 0 {
            SectionKind::Code
        } else if h.flags & SHF_ALLOC != 0 && h.flags & SHF_WRITE != 0 {
            SectionKind::Data
        } else if h.flags & SHF_ALLOC != 0 {
            SectionKind::ReadOnly
        } else {
            SectionKind::Other
        };
        map[i] = sections.len();
        sections.push(Section { name, size: h.size, kind });
    }
    // The full symbol table, or the dynamic one of a stripped file.
    let symtab = headers.iter().find(|h| h.ty == 2).or_else(|| headers.iter().find(|h| h.ty == 11));
    let mut syms = Vec::new();
    if let Some(st) = symtab {
        let str_off = headers.get(st.link as usize).map_or(0, |s| s.offset);
        let ent = if st.entsize != 0 { st.entsize } else if is64 { 24 } else { 16 };
        for i in 1..st.size / ent {
            let o = st.offset + i * ent;
            let (name, info, shndx, value, size) = if is64 {
                (r.u32(o)?, r.u8(o + 4)?, r.u16(o + 6)?, r.u64(o + 8)?, r.u64(o + 16)?)
            } else {
                (r.u32(o)?, r.u8(o + 12)?, r.u16(o + 14)?, r.u32(o + 4)? as u64, r.u32(o + 8)? as u64)
            };
            let ty = info & 0xf;
            // Functions, objects and TLS objects defined in a section.
            if !matches!(ty, 1 | 2 | 6) || shndx == 0 || shndx >= 0xff00 {
                continue;
            }
            let Some(&sec) = map.get(shndx as usize).filter(|&&s| s != usize::MAX) else { continue };
            let name = r.cstr(str_off + name as u64);
            if name.is_empty() {
                continue;
            }
            syms.push((name.into_owned(), value, sec, size));
        }
    }
    Ok(Binary {
        format: format!("ELF {}-bit {}", if is64 { 64 } else { 32 }, if be { "MSB" } else { "LSB" }),
        arch: elf_machine(machine),
        file_size: 0,
        sections,
        symbols: dedup_sized(syms),
        note: None,
    })
}

// ---------------------------------------------------------------- Mach-O

fn macho_cpu(cpu: u32) -> String {
    match cpu {
        0x0100_000c => "arm64".into(),
        0x0200_000c => "arm64_32".into(),
        0x0100_0007 => "x86_64".into(),
        7 => "i386".into(),
        12 => "arm".into(),
        c => format!("cpu {c:#x}"),
    }
}

fn fat_macho(data: &[u8]) -> Result<Binary, String> {
    let r = Reader { d: data, be: true };
    let wide = r.u32(0)? == 0xcafe_babf;
    let n = r.u32(4)?;
    let entry = if wide { 32 } else { 20 };
    // The slice of this machine's architecture, or the first.
    let host: u32 = if cfg!(target_arch = "aarch64") { 0x0100_000c } else { 0x0100_0007 };
    let mut chosen = None;
    for i in 0..n.min(64) as u64 {
        let o = 8 + i * entry;
        let cpu = r.u32(o)?;
        let offset = if wide { r.u64(o + 8)? } else { r.u32(o + 8)? as u64 };
        if chosen.is_none() || cpu == host {
            chosen = Some(offset);
        }
    }
    let off = chosen.ok_or("universal binary without architectures")?;
    let mut bin = macho(data, off)?;
    bin.format = "Mach-O universal (64-bit slice)".into();
    Ok(bin)
}

fn macho(data: &[u8], base: u64) -> Result<Binary, String> {
    let r = Reader { d: data, be: false };
    let magic = r.u32(base)?;
    if magic == 0xfeed_face {
        return Err("32-bit Mach-O files are not supported".into());
    }
    let cpu = r.u32(base + 4)?;
    let filetype = r.u32(base + 12)?;
    let ncmds = r.u32(base + 16)?;
    let mut off = base + 32;
    let mut sections: Vec<Section> = Vec::new();
    let mut sect_range: Vec<(u64, u64)> = Vec::new();
    let mut symtab = None;
    let mut linkedit = None;
    for _ in 0..ncmds {
        let cmd = r.u32(off)?;
        let size = r.u32(off + 4)? as u64;
        if size < 8 {
            return Err("Mach-O: bad load command".into());
        }
        match cmd {
            0x19 => {
                let segname = String::from_utf8_lossy(r.bytes(off + 8, 16)?).trim_end_matches('\0').to_string();
                let nsects = r.u32(off + 64)? as u64;
                if segname == "__LINKEDIT" {
                    linkedit = Some(r.u64(off + 48)?);
                }
                for s in 0..nsects {
                    let so = off + 72 + s * 80;
                    let sect = String::from_utf8_lossy(r.bytes(so, 16)?).trim_end_matches('\0').to_string();
                    let seg = String::from_utf8_lossy(r.bytes(so + 16, 16)?).trim_end_matches('\0').to_string();
                    let addr = r.u64(so + 32)?;
                    let size = r.u64(so + 40)?;
                    let flags = r.u32(so + 64)?;
                    let kind = if seg == "__DWARF" {
                        SectionKind::Debug
                    } else if matches!(flags & 0xff, 0x1 | 0xc | 0x12) {
                        SectionKind::Bss
                    } else if flags & 0x8000_0400 != 0 {
                        SectionKind::Code
                    } else if seg.starts_with("__DATA") {
                        SectionKind::Data
                    } else if seg == "__TEXT" || seg.is_empty() && sect.starts_with("__const") {
                        SectionKind::ReadOnly
                    } else {
                        SectionKind::Other
                    };
                    // Objects (MH_OBJECT) put every section in one unnamed segment.
                    let name = if seg.is_empty() { sect } else { format!("{seg},{sect}") };
                    sections.push(Section { name, size, kind });
                    sect_range.push((addr, addr + size));
                }
            }
            0x2 => symtab = Some((r.u32(off + 8)? as u64, r.u32(off + 12)? as u64, r.u32(off + 16)? as u64)),
            _ => {}
        }
        off += size;
    }
    if let Some(size) = linkedit.filter(|&s| s > 0) {
        // Not a section, but often a large part of an executable.
        sections.push(Section { name: "__LINKEDIT".into(), size, kind: SectionKind::Other });
    }
    let mut syms = Vec::new();
    if let Some((symoff, nsyms, stroff)) = symtab {
        for i in 0..nsyms {
            let o = base + symoff + i * 16;
            let strx = r.u32(o)? as u64;
            let ty = r.u8(o + 4)?;
            let sect = r.u8(o + 5)? as usize;
            let value = r.u64(o + 8)?;
            // Defined in a section (N_SECT), not a debugging (stab) entry.
            if ty & 0xe0 != 0 || ty & 0x0e != 0x0e || sect == 0 || sect > sect_range.len() {
                continue;
            }
            let name = r.cstr(base + stroff + strx);
            if name.is_empty() {
                continue;
            }
            syms.push((name.into_owned(), value, sect - 1));
        }
    }
    let symbols = sizes_from_addresses(syms, |s| sect_range.get(s).map(|r| r.1));
    let kind = match filetype {
        1 => "object",
        2 => "executable",
        6 => "dylib",
        8 => "bundle",
        _ => "file",
    };
    Ok(Binary { format: format!("Mach-O 64-bit {kind}"), arch: macho_cpu(cpu), file_size: 0, sections, symbols, note: None })
}

// --------------------------------------------------------------- PE/COFF

fn coff_machine(m: u16) -> Option<&'static str> {
    Some(match m {
        0x8664 => "x86_64",
        0x14c => "x86",
        0xaa64 => "aarch64",
        0x1c4 => "arm",
        _ => return None,
    })
}

fn pe(data: &[u8]) -> Result<Binary, String> {
    let r = Reader { d: data, be: false };
    let lfanew = r.u32(0x3c)? as u64;
    if r.bytes(lfanew, 4)? != b"PE\0\0" {
        return Err("PE: missing signature".into());
    }
    let magic = r.u16(lfanew + 24)?;
    let format = if magic == 0x20b { "PE32+" } else { "PE32" };
    coff(data, lfanew + 4, true, format)
}

fn coff(data: &[u8], hdr: u64, image: bool, format: &str) -> Result<Binary, String> {
    let r = Reader { d: data, be: false };
    let machine = r.u16(hdr)?;
    let nsections = r.u16(hdr + 2)? as u64;
    let symptr = r.u32(hdr + 8)? as u64;
    let nsyms = r.u32(hdr + 12)? as u64;
    let opt_size = r.u16(hdr + 16)? as u64;
    let strtab = symptr + nsyms * 18;
    let long_name = |off: u64| r.cstr(strtab + off).into_owned();
    let mut sections = Vec::new();
    let mut ends = Vec::new();
    let table = hdr + 20 + opt_size;
    for i in 0..nsections {
        let o = table + i * 40;
        let raw = r.bytes(o, 8)?;
        let short = String::from_utf8_lossy(raw).trim_end_matches('\0').to_string();
        let name = match short.strip_prefix('/').and_then(|n| n.parse::<u64>().ok()) {
            Some(off) if symptr != 0 => long_name(off),
            _ => short,
        };
        let vsize = r.u32(o + 8)? as u64;
        let raw_size = r.u32(o + 16)? as u64;
        let flags = r.u32(o + 36)?;
        let size = if image && vsize != 0 { vsize } else { raw_size };
        let kind = if name.starts_with(".debug") {
            SectionKind::Debug
        } else if flags & 0x0000_0800 != 0 || flags & 0x0000_0200 != 0 {
            // LNK_REMOVE / LNK_INFO: directives, not loaded.
            SectionKind::Other
        } else if flags & 0x80 != 0 && raw_size == 0 || name == ".bss" {
            SectionKind::Bss
        } else if flags & 0x20 != 0 || flags & 0x2000_0000 != 0 {
            SectionKind::Code
        } else if flags & 0x8000_0000 != 0 {
            SectionKind::Data
        } else if flags & 0x4000_0000 != 0 {
            SectionKind::ReadOnly
        } else {
            SectionKind::Other
        };
        sections.push(Section { name, size, kind });
        ends.push(size);
    }
    let mut syms = Vec::new();
    let mut i = 0;
    while symptr != 0 && i < nsyms {
        let o = symptr + i * 18;
        let raw = r.bytes(o, 8)?;
        let name = if raw[..4] == [0, 0, 0, 0] {
            long_name(u32::from_le_bytes(raw[4..8].try_into().unwrap()) as u64)
        } else {
            String::from_utf8_lossy(raw).trim_end_matches('\0').to_string()
        };
        let value = r.u32(o + 8)? as u64;
        let secnum = r.u16(o + 12)? as i16;
        let class = r.u8(o + 16)?;
        let aux = r.u8(o + 17)? as u64;
        i += 1 + aux;
        // External (2) or static (3) symbols in a section; not the
        // section symbols themselves.
        if secnum <= 0 || !matches!(class, 2 | 3) || name.is_empty() {
            continue;
        }
        let sec = secnum as usize - 1;
        if sections.get(sec).is_none_or(|s| s.name == name || class == 3 && name.starts_with('.') || name.starts_with('$')) {
            continue;
        }
        syms.push((name, value, sec));
    }
    let note = (symptr == 0 && image).then(|| "no COFF symbol table (PE images keep their symbols in a PDB)".to_string());
    Ok(Binary {
        format: format.to_string(),
        arch: coff_machine(machine).map_or_else(|| format!("machine {machine:#x}"), str::to_string),
        file_size: 0,
        sections,
        symbols: sizes_from_addresses(syms, |s| ends.get(s).copied()),
        note,
    })
}

// ----------------------------------------------------------- WebAssembly

struct Leb<'a> {
    d: &'a [u8],
    pos: usize,
}

impl<'a> Leb<'a> {
    fn u8(&mut self) -> Result<u8, String> {
        let b = *self.d.get(self.pos).ok_or("wasm: truncated")?;
        self.pos += 1;
        Ok(b)
    }
    fn uleb(&mut self) -> Result<u64, String> {
        let mut x = 0u64;
        let mut shift = 0;
        loop {
            let b = self.u8()?;
            if shift < 64 {
                x |= ((b & 0x7f) as u64) << shift;
            }
            if b & 0x80 == 0 {
                return Ok(x);
            }
            shift += 7;
            if shift > 70 {
                return Err("wasm: bad LEB128".into());
            }
        }
    }
    fn bytes(&mut self, n: u64) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n as usize).filter(|&e| e <= self.d.len()).ok_or("wasm: truncated")?;
        let b = &self.d[self.pos..end];
        self.pos = end;
        Ok(b)
    }
    fn name(&mut self) -> Result<String, String> {
        let n = self.uleb()?;
        Ok(String::from_utf8_lossy(self.bytes(n)?).into_owned())
    }
    fn limits(&mut self) -> Result<(), String> {
        let flags = self.u8()?;
        self.uleb()?;
        if flags & 1 != 0 {
            self.uleb()?;
        }
        Ok(())
    }
}

fn wasm_section_name(id: u8) -> &'static str {
    match id {
        1 => "type",
        2 => "import",
        3 => "function",
        4 => "table",
        5 => "memory",
        6 => "global",
        7 => "export",
        8 => "start",
        9 => "element",
        10 => "code",
        11 => "data",
        12 => "datacount",
        13 => "tag",
        _ => "unknown",
    }
}

fn wasm(data: &[u8]) -> Result<Binary, String> {
    if data.len() < 8 {
        return Err("wasm: truncated header".into());
    }
    let mut p = Leb { d: data, pos: 8 };
    let mut sections = Vec::new();
    let mut imported_funcs = 0u64;
    // The size of each function body, in function order.
    let mut bodies: Vec<u64> = Vec::new();
    let mut code_section = None;
    let mut data_section = None;
    let mut segments = 0u64;
    let mut names: std::collections::HashMap<u64, String> = std::collections::HashMap::new();
    let mut export_names: std::collections::HashMap<u64, String> = std::collections::HashMap::new();
    let mut data_syms: Vec<(String, u64, u64)> = Vec::new();
    while p.pos < data.len() {
        let start = p.pos;
        let id = p.u8()?;
        let len = p.uleb()?;
        let payload = p.bytes(len)?;
        let total = (p.pos - start) as u64;
        let mut s = Leb { d: payload, pos: 0 };
        let (name, kind) = match id {
            0 => {
                let n = s.name()?;
                let kind = if n.starts_with(".debug") || n == "name" || n.starts_with("sourceMappingURL") {
                    SectionKind::Debug
                } else {
                    SectionKind::Other
                };
                match n.as_str() {
                    "name" => wasm_names(&mut s, &mut names).ok(),
                    "linking" => wasm_linking(&mut s, &mut names, &mut data_syms).ok(),
                    _ => None,
                };
                (format!("custom {n}"), kind)
            }
            2 => {
                for _ in 0..s.uleb()? {
                    s.name()?;
                    s.name()?;
                    match s.u8()? {
                        0 => {
                            s.uleb()?;
                            imported_funcs += 1;
                        }
                        1 => {
                            s.u8()?;
                            s.limits()?;
                        }
                        2 => s.limits()?,
                        3 => {
                            s.u8()?;
                            s.u8()?;
                        }
                        4 => {
                            s.u8()?;
                            s.uleb()?;
                        }
                        k => return Err(format!("wasm: unknown import kind {k}")),
                    }
                }
                ("import".into(), SectionKind::Other)
            }
            7 => {
                for _ in 0..s.uleb()? {
                    let n = s.name()?;
                    let kind = s.u8()?;
                    let idx = s.uleb()?;
                    if kind == 0 {
                        export_names.entry(idx).or_insert(n);
                    }
                }
                ("export".into(), SectionKind::Other)
            }
            10 => {
                code_section = Some(sections.len());
                for _ in 0..s.uleb()? {
                    let before = s.pos;
                    let size = s.uleb()?;
                    s.bytes(size)?;
                    bodies.push((s.pos - before) as u64);
                }
                ("code".into(), SectionKind::Code)
            }
            11 => {
                data_section = Some(sections.len());
                for _ in 0..s.uleb()? {
                    let flags = s.uleb()?;
                    if flags == 2 {
                        s.uleb()?;
                    }
                    if flags != 1 {
                        // The offset expression, up to `end`.
                        while s.u8()? != 0x0b {}
                    }
                    let n = s.uleb()?;
                    s.bytes(n)?;
                    segments += 1;
                }
                ("data".into(), SectionKind::Data)
            }
            1 | 3 | 4 | 5 | 6 | 8 | 9 | 12 | 13 => (wasm_section_name(id).into(), SectionKind::Other),
            _ => (format!("section {id}"), SectionKind::Other),
        };
        sections.push(Section { name, size: total, kind });
    }
    let mut symbols = Vec::new();
    if let Some(code) = code_section {
        for (i, size) in bodies.iter().enumerate() {
            let idx = imported_funcs + i as u64;
            let name = names.get(&idx).or_else(|| export_names.get(&idx)).cloned().unwrap_or_else(|| format!("func[{idx}]"));
            symbols.push(Symbol { name, size: *size, section: code });
        }
    }
    if let Some(data) = data_section {
        for (name, seg, size) in data_syms {
            if seg < segments && size > 0 {
                symbols.push(Symbol { name, size, section: data });
            }
        }
    }
    let note = (code_section.is_some() && names.is_empty() && export_names.is_empty())
        .then(|| "no `name` section: functions are numbered".to_string());
    Ok(Binary { format: "WebAssembly".into(), arch: "wasm32".into(), file_size: 0, sections, symbols, note })
}

/// The function names of a `name` custom section.
fn wasm_names(s: &mut Leb, names: &mut std::collections::HashMap<u64, String>) -> Result<(), String> {
    while s.pos < s.d.len() {
        let id = s.u8()?;
        let len = s.uleb()?;
        let sub = s.bytes(len)?;
        if id == 1 {
            let mut f = Leb { d: sub, pos: 0 };
            for _ in 0..f.uleb()? {
                let idx = f.uleb()?;
                let n = f.name()?;
                names.insert(idx, n);
            }
        }
    }
    Ok(())
}

/// The symbol table of a relocatable object's `linking` section: function
/// names, and the data symbols with their sizes.
fn wasm_linking(
    s: &mut Leb,
    names: &mut std::collections::HashMap<u64, String>,
    data_syms: &mut Vec<(String, u64, u64)>,
) -> Result<(), String> {
    const UNDEFINED: u64 = 0x10;
    const EXPLICIT_NAME: u64 = 0x40;
    s.uleb()?;
    while s.pos < s.d.len() {
        let ty = s.u8()?;
        let len = s.uleb()?;
        let sub = s.bytes(len)?;
        if ty != 8 {
            continue;
        }
        let mut t = Leb { d: sub, pos: 0 };
        for _ in 0..t.uleb()? {
            let kind = t.u8()?;
            let flags = t.uleb()?;
            match kind {
                0 | 2 | 4 | 5 => {
                    let idx = t.uleb()?;
                    if flags & UNDEFINED == 0 || flags & EXPLICIT_NAME != 0 {
                        let n = t.name()?;
                        if kind == 0 && flags & UNDEFINED == 0 {
                            names.entry(idx).or_insert(n);
                        }
                    }
                }
                1 => {
                    let n = t.name()?;
                    if flags & UNDEFINED == 0 {
                        let seg = t.uleb()?;
                        t.uleb()?;
                        let size = t.uleb()?;
                        data_syms.push((n, seg, size));
                    }
                }
                3 => {
                    t.uleb()?;
                }
                k => return Err(format!("wasm: unknown symbol kind {k}")),
            }
        }
    }
    Ok(())
}
