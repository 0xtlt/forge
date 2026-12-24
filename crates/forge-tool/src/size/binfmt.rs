//! Direct section/symbol parsers for ELF (32/64-bit), Mach-O (64-bit), PE/COFF, and WebAssembly (modules + components).

use std::collections::HashMap;

use crate::binfmt::{self, Reader, StrTab, add, mul};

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
    pub name: String,
    pub size: u64,
    pub section: usize,
}

#[derive(Debug, Clone)]
pub struct Binary {
    pub format: String,
    pub arch: String,
    pub file_size: u64,
    pub sections: Vec<Section>,
    pub symbols: Vec<Symbol>,
    pub note: Option<String>,
}

pub fn parse(data: &[u8]) -> Result<Binary, String> {
    let mut bin = if data.starts_with(b"\x7fELF") {
        elf(data)
    } else if data.starts_with(b"\0asm") {
        if wasm_layer(data) == Some(0) { wasm(data) } else { wasm_component(data) }
    } else if data.starts_with(b"MZ") {
        pe(data)
    } else if data.len() >= 4 && matches!(u32::from_le_bytes(data[..4].try_into().unwrap()), 0xfeed_facf | 0xfeed_face) {
        macho(data)
    } else if data.len() >= 4 && matches!(u32::from_be_bytes(data[..4].try_into().unwrap()), 0xcafe_babe | 0xcafe_babf) {
        fat_macho(data)
    } else if is_bigobj(data) || data.len() >= 20 && coff_machine(u16::from_le_bytes([data[0], data[1]])).is_some() {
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

fn c_str(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).trim_end_matches('\0').to_string()
}

fn sizes_from_addresses(mut syms: Vec<(String, u64, usize)>, section_range: impl Fn(usize) -> Option<(u64, u64)>) -> Vec<Symbol> {
    syms.sort_by_key(|s| (s.2, s.1, prefer(&s.0)));
    syms.dedup_by(|b, a| a.2 == b.2 && a.1 == b.1);
    syms.retain(|s| section_range(s.2).is_some_and(|(start, end)| (start..end).contains(&s.1)));
    let mut out = Vec::with_capacity(syms.len());
    for (i, (name, addr, sec)) in syms.iter().enumerate() {
        let end = match syms.get(i + 1) {
            Some(next) if next.2 == *sec => next.1,
            _ => match section_range(*sec) {
                Some((_, e)) => e,
                None => continue,
            },
        };
        if end > *addr {
            out.push(Symbol { name: name.clone(), size: end - addr, section: *sec });
        }
    }
    out
}

/// Alias priority: Rust mangled names first, compiler local labels last.
fn prefer(name: &str) -> u8 {
    if name.starts_with("_ZN") || name.starts_with("__ZN") || name.starts_with("_R") || name.starts_with("__R") {
        0
    } else if name.starts_with("ltmp") || name.starts_with(".L") || name.starts_with("l_") {
        2
    } else {
        1
    }
}

fn dedup_sized(mut syms: Vec<(String, u64, usize, u64)>) -> Vec<Symbol> {
    syms.retain(|s| s.3 > 0);
    syms.sort_by_key(|s| (s.2, s.1, prefer(&s.0)));
    syms.dedup_by(|b, a| a.2 == b.2 && a.1 == b.1);
    syms.into_iter().map(|(name, _, section, size)| Symbol { name, size, section }).collect()
}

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
    const SHT_SYMTAB_SHNDX: u32 = 18;
    let mut hdr = binfmt::parse_elf_header(data)?;
    let r = Reader { d: data, be: hdr.be };
    binfmt::resolve_elf_sections(r, &mut hdr)?;
    if hdr.shnum > 1 << 20 {
        return Err("ELF: too many sections".into());
    }
    let headers: Vec<binfmt::ElfSh> = (0..hdr.shnum).map(|i| binfmt::elf_section_header(r, &hdr, i)).collect::<Result<_, _>>()?;
    let table_of = |i: u64| usize::try_from(i).ok().and_then(|i| headers.get(i)).map_or_else(StrTab::default, |h| r.strtab(h.offset, h.size));
    let shstrtab = table_of(hdr.shstrndx);
    let mut map = vec![usize::MAX; headers.len()];
    let mut sections = Vec::new();
    for (i, h) in headers.iter().enumerate() {
        if h.ty == 0 {
            continue;
        }
        let name = shstrtab.get(h.name as u64).into_owned();
        let kind = if name.starts_with(".debug") || name.starts_with(".zdebug") {
            SectionKind::Debug
        } else if h.ty == 8 {
            SectionKind::Bss
        } else if h.flags & 4 != 0 {
            SectionKind::Code
        } else if h.flags & 2 != 0 && h.flags & 1 != 0 {
            SectionKind::Data
        } else if h.flags & 2 != 0 {
            SectionKind::ReadOnly
        } else {
            SectionKind::Other
        };
        map[i] = sections.len();
        sections.push(Section { name, size: h.size, kind });
    }
    let symtab = headers.iter().position(|h| h.ty == 2).or_else(|| headers.iter().position(|h| h.ty == 11));
    let mut syms = Vec::new();
    if let Some(sti) = symtab {
        let st = &headers[sti];
        let strtab = table_of(st.link as u64);
        let min = if hdr.is64 { 24 } else { 16 };
        let ent = if st.entsize != 0 { st.entsize } else { min };
        if ent < min {
            return Err("ELF: bad symbol size".into());
        }
        let table = r.sub(st.offset, st.size)?;
        let xindex = headers
            .iter()
            .find(|h| h.ty == SHT_SYMTAB_SHNDX && h.link as usize == sti)
            .and_then(|x| r.sub(x.offset, x.size).ok());
        for i in 1..st.size / ent {
            let e = table.sub(mul(i, ent)?, ent)?;
            let (name, info, shndx, value, size) = if hdr.is64 {
                (e.u32(0)?, e.u8(4)?, e.u16(6)? as u64, e.u64(8)?, e.u64(16)?)
            } else {
                (e.u32(0)?, e.u8(12)?, e.u16(14)? as u64, e.u32(4)? as u64, e.u32(8)? as u64)
            };
            let shndx = match shndx {
                0xffff => match xindex.and_then(|x| x.u32(mul(i, 4).ok()?).ok()) {
                    Some(n) => u64::from(n),
                    None => continue,
                },
                0xff00.. => continue,
                n => n,
            };
            if shndx == 0 {
                continue;
            }
            // STT_OBJECT (1), STT_FUNC (2), STT_TLS (6), STT_GNU_IFUNC (10).
            if !matches!(info & 0xf, 1 | 2 | 6 | 10) {
                continue;
            }
            let Some(&sec) = map.get(shndx as usize).filter(|&&s| s != usize::MAX) else { continue };
            let name = strtab.get(name as u64);
            if !name.is_empty() {
                syms.push((name.into_owned(), value, sec, size));
            }
        }
    }
    Ok(Binary {
        format: format!("ELF {}-bit {}", if hdr.is64 { 64 } else { 32 }, if hdr.be { "MSB" } else { "LSB" }),
        arch: elf_machine(hdr.machine),
        file_size: 0,
        sections,
        symbols: dedup_sized(syms),
        note: None,
    })
}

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
    let arches = binfmt::parse_fat_macho(data)?;
    let host = binfmt::host_macho_cpu().unwrap_or(0x0100_0007);
    let chosen = arches.iter().find(|a| a.cpu == host).or_else(|| arches.first()).ok_or("universal binary without architectures")?;
    let mut bin = macho(Reader { d: data, be: true }.bytes(chosen.offset, chosen.size)?)?;
    bin.format = "Mach-O universal (64-bit slice)".into();
    Ok(bin)
}

fn macho(data: &[u8]) -> Result<Binary, String> {
    let hdr = binfmt::parse_macho_header(data)?;
    if hdr.be {
        return Err("Mach-O: bad magic".into());
    }
    if !hdr.is64 {
        return Err("32-bit Mach-O files are not supported".into());
    }
    let r = Reader { d: data, be: false };
    let cmds = r.sub(32, hdr.sizeofcmds)?;
    let (mut sections, mut sect_range, mut symtab, mut linkedit) = (Vec::new(), Vec::new(), None, None);
    binfmt::for_each_macho_cmd(cmds, hdr.ncmds, |cmd, c| {
        match cmd {
            0x19 => {
                if c_str(c.bytes(8, 16)?) == "__LINKEDIT" {
                    linkedit = Some(c.u64(48)?);
                }
                for s in 0..c.u32(64)? as u64 {
                    let sc = c.sub(add(72, mul(s, 80)?)?, 80)?;
                    let (sect, seg) = (c_str(sc.bytes(0, 16)?), c_str(sc.bytes(16, 16)?));
                    let (addr, size, flags) = (sc.u64(32)?, sc.u64(40)?, sc.u32(64)?);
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
                    let name = if seg.is_empty() { sect } else { format!("{seg},{sect}") };
                    sections.push(Section { name, size, kind });
                    sect_range.push((addr, addr.saturating_add(size)));
                }
            }
            0x2 => symtab = Some(binfmt::parse_macho_symtab(c)?),
            _ => {}
        }
        Ok(true)
    })?;
    if let Some(size) = linkedit.filter(|&s| s > 0) {
        sections.push(Section { name: "__LINKEDIT".into(), size, kind: SectionKind::Other });
    }
    let mut syms = Vec::new();
    if let Some(st) = symtab {
        let table = r.sub(st.symoff, mul(st.nsyms, 16)?)?;
        let strtab = r.strtab(st.stroff, st.strsize);
        for i in 0..st.nsyms {
            let e = table.sub(i * 16, 16)?;
            let (strx, ty, sect, value) = (e.u32(0)? as u64, e.u8(4)?, e.u8(5)? as usize, e.u64(8)?);
            if ty & 0xe0 != 0 || ty & 0x0e != 0x0e || sect == 0 || sect > sect_range.len() {
                continue;
            }
            let name = strtab.get(strx);
            if !name.is_empty() {
                syms.push((name.into_owned(), value, sect - 1));
            }
        }
    }
    let kind = match hdr.filetype {
        1 => "object",
        2 => "executable",
        6 => "dylib",
        8 => "bundle",
        _ => "file",
    };
    Ok(Binary {
        format: format!("Mach-O 64-bit {kind}"),
        arch: macho_cpu(hdr.cpu),
        file_size: 0,
        sections,
        symbols: sizes_from_addresses(syms, |s| sect_range.get(s).copied()),
        note: None,
    })
}

fn coff_machine(m: u16) -> Option<&'static str> {
    Some(match m {
        0x8664 => "x86_64",
        0x14c => "x86",
        0xaa64 => "aarch64",
        0x1c4 => "arm",
        _ => return None,
    })
}

/// `ANON_OBJECT_HEADER_BIGOBJ`: 32-bit section counts/indices and 20-byte symbols.
fn is_bigobj(data: &[u8]) -> bool {
    const MAGIC: [u8; 16] = [0xc7, 0xa1, 0xba, 0xd1, 0xee, 0xba, 0xa9, 0x4b, 0xaf, 0x20, 0xfa, 0xf6, 0x6a, 0xa4, 0xdc, 0xb8];
    data.len() >= 56 && data[..4] == [0, 0, 0xff, 0xff] && u16::from_le_bytes([data[4], data[5]]) >= 2 && data[12..28] == MAGIC
}

fn pe(data: &[u8]) -> Result<Binary, String> {
    let hdr = binfmt::parse_pe_header(data)?;
    coff(data, hdr.coff_off, true, if hdr.is64 { "PE32+" } else { "PE32" })
}

fn coff(data: &[u8], hdr: u64, image: bool, format: &str) -> Result<Binary, String> {
    let r = Reader { d: data, be: false };
    let big = !image && is_bigobj(data);
    let (machine, nsections, symptr, nsyms, opt_size, sym_size) = if big {
        (r.u16(6)?, r.u32(44)? as u64, r.u32(48)? as u64, r.u32(52)? as u64, 0, 20)
    } else {
        (r.u16(hdr)?, r.u16(hdr + 2)? as u64, r.u32(hdr + 8)? as u64, r.u32(hdr + 12)? as u64, r.u16(hdr + 16)? as u64, 18)
    };
    let strtab = if symptr == 0 {
        StrTab::default()
    } else {
        let at = add(symptr, mul(nsyms, sym_size)?)?;
        r.u32(at).map_or_else(|_| StrTab::default(), |size| r.strtab(at, size as u64))
    };
    let mut sections = Vec::new();
    let mut ends = Vec::new();
    let table = if big { 56 } else { add(hdr + 20, opt_size)? };
    for i in 0..nsections {
        let sh = r.sub(add(table, i * 40)?, 40)?;
        let short = c_str(sh.bytes(0, 8)?);
        let name = match short.strip_prefix('/').and_then(|n| n.parse::<u64>().ok()) {
            Some(off) if symptr != 0 => strtab.get(off).into_owned(),
            _ => short,
        };
        let (vsize, raw_size, flags) = (sh.u32(8)? as u64, sh.u32(16)? as u64, sh.u32(36)?);
        let size = if image && vsize != 0 { vsize } else { raw_size };
        let kind = if name.starts_with(".debug") {
            SectionKind::Debug
        } else if flags & 0x0000_0a00 != 0 {
            SectionKind::Other
        } else if flags & 0x80 != 0 && raw_size == 0 || name == ".bss" {
            SectionKind::Bss
        } else if flags & 0x2000_0020 != 0 {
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
    let (mut syms, mut i) = (Vec::new(), 0);
    while symptr != 0 && i < nsyms {
        let e = r.sub(add(symptr, i * sym_size)?, sym_size)?;
        let raw = e.bytes(0, 8)?;
        let name = if raw[..4] == [0, 0, 0, 0] {
            strtab.get(u32::from_le_bytes(raw[4..8].try_into().unwrap()) as u64).into_owned()
        } else {
            c_str(raw)
        };
        let value = e.u32(8)? as u64;
        let (secnum, class, aux) = if big {
            (e.u32(12)? as i32 as i64, e.u8(18)?, e.u8(19)? as u64)
        } else {
            (e.u16(12)? as i16 as i64, e.u8(16)?, e.u8(17)? as u64)
        };
        i += 1 + aux;
        if secnum <= 0 || !matches!(class, 2 | 3) || name.is_empty() {
            continue;
        }
        let sec = secnum as usize - 1;
        if sections.get(sec).is_some_and(|s| s.name != name && !(class == 3 && name.starts_with('.')) && !name.starts_with('$')) {
            syms.push((name, value, sec));
        }
    }
    Ok(Binary {
        format: format.to_string(),
        arch: coff_machine(machine).map_or_else(|| format!("machine {machine:#x}"), str::to_string),
        file_size: 0,
        sections,
        symbols: sizes_from_addresses(syms, |s| ends.get(s).map(|&end| (0, end))),
        note: (symptr == 0 && image).then(|| "no COFF symbol table (PE images keep their symbols in a PDB)".to_string()),
    })
}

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
        let (mut x, mut shift) = (0u64, 0);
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
        let end = usize::try_from(n).ok().and_then(|n| self.pos.checked_add(n)).filter(|&e| e <= self.d.len()).ok_or("wasm: truncated")?;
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
    fn valtype(&mut self) -> Result<(), String> {
        if matches!(self.u8()?, 0x63 | 0x64) {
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

fn wasm_layer(data: &[u8]) -> Option<u16> {
    data.get(6..8).map(|layer| u16::from_le_bytes([layer[0], layer[1]]))
}

const WASM_MODULE_HEADER: &[u8; 8] = b"\0asm\x01\0\0\0";
const WASM_COMPONENT_HEADER: &[u8; 8] = b"\0asm\x0d\0\x01\0";
const WASM_COMPONENT_DEPTH: u32 = 64;

fn wasm_component_section_name(id: u8) -> Option<&'static str> {
    Some(match id {
        2 => "core instance",
        3 => "core type",
        5 => "instance",
        6 => "alias",
        7 => "type",
        8 => "canon",
        9 => "start",
        10 => "import",
        11 => "export",
        12 => "value",
        _ => return None,
    })
}

#[derive(Default)]
struct WasmComponent {
    sections: Vec<Section>,
    by_name: HashMap<String, usize>,
    symbols: Vec<Symbol>,
    modules: u64,
    unnamed: u64,
}

impl WasmComponent {
    fn add(&mut self, name: String, kind: SectionKind, size: u64) -> usize {
        let index = *self.by_name.entry(name).or_insert_with_key(|name| {
            self.sections.push(Section { name: name.clone(), size: 0, kind });
            self.sections.len() - 1
        });
        self.sections[index].size = self.sections[index].size.saturating_add(size);
        index
    }

    fn read(&mut self, data: &[u8], depth: u32) -> Result<(), String> {
        let mut p = Leb { d: data, pos: 8 };
        while p.pos < data.len() {
            let start = p.pos;
            let (id, len) = (p.u8()?, p.uleb()?);
            let payload = p.bytes(len)?;
            let total = (p.pos - start) as u64;
            let wrapper = total - (payload.len() as u64).saturating_sub(8);
            match id {
                0 => {
                    let n = Leb { d: payload, pos: 0 }.name()?;
                    let kind = if n == "component-name" { SectionKind::Debug } else { SectionKind::Other };
                    self.add(format!("component custom {n}"), kind, total);
                }
                1 => {
                    let k = self.modules;
                    self.modules += 1;
                    if !payload.starts_with(WASM_MODULE_HEADER) {
                        return Err(format!("wasm: core module {k} of the component has no module header"));
                    }
                    let module = wasm_module(payload, &format!("module[{k}].")).map_err(|e| format!("{e} (core module {k} of the component)"))?;
                    self.unnamed += module.note.is_some() as u64;
                    self.add("core module header".into(), SectionKind::Other, wrapper);
                    let sections: Vec<usize> = module.sections.into_iter().map(|s| self.add(s.name, s.kind, s.size)).collect();
                    self.symbols.extend(module.symbols.into_iter().map(|s| Symbol { section: sections[s.section], ..s }));
                }
                4 => {
                    if !payload.starts_with(WASM_COMPONENT_HEADER) {
                        return Err("wasm: a nested component has no component header".into());
                    }
                    if depth >= WASM_COMPONENT_DEPTH {
                        return Err(format!("wasm: more than {WASM_COMPONENT_DEPTH} components nested in one another"));
                    }
                    self.add("component header".into(), SectionKind::Other, wrapper);
                    self.read(payload, depth + 1)?;
                }
                _ => {
                    let name = wasm_component_section_name(id).map_or_else(|| format!("component section {id}"), |n| format!("component {n}"));
                    self.add(name, SectionKind::Other, total);
                }
            }
        }
        Ok(())
    }
}

fn wasm_component(data: &[u8]) -> Result<Binary, String> {
    if data.len() < 8 {
        return Err("wasm: truncated header".into());
    }
    if !data.starts_with(WASM_COMPONENT_HEADER) {
        let (version, layer) = (u16::from_le_bytes([data[4], data[5]]), u16::from_le_bytes([data[6], data[7]]));
        return Err(format!("wasm: unsupported version {version:#x} of layer {layer} (a component is version 0xd of layer 1)"));
    }
    let mut c = WasmComponent::default();
    c.read(data, 0)?;
    let note = if c.modules == 0 {
        Some("no core module in the component".to_string())
    } else {
        (c.unnamed > 0).then(|| format!("no `name` section in {} of {} core modules: their functions are numbered", c.unnamed, c.modules))
    };
    Ok(Binary { format: "WebAssembly component".into(), arch: "wasm32".into(), file_size: 0, sections: c.sections, symbols: c.symbols, note })
}

fn wasm(data: &[u8]) -> Result<Binary, String> {
    wasm_module(data, "")
}

fn wasm_module(data: &[u8], unnamed: &str) -> Result<Binary, String> {
    if data.len() < 8 {
        return Err("wasm: truncated header".into());
    }
    let mut p = Leb { d: data, pos: 8 };
    let (mut sections, mut bodies, mut data_syms) = (Vec::new(), Vec::new(), Vec::new());
    let (mut imported_funcs, mut segments, mut code_section, mut data_section) = (0u64, 0u64, None, None);
    let (mut names, mut export_names) = (HashMap::new(), HashMap::new());
    while p.pos < data.len() {
        let start = p.pos;
        let (id, len) = (p.u8()?, p.uleb()?);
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
                    "name" => {
                        let _ = wasm_names(&mut s, &mut names);
                    }
                    "linking" => {
                        let _ = wasm_linking(&mut s, &mut names, &mut data_syms);
                    }
                    _ => {}
                }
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
                            s.valtype()?;
                            s.limits()?;
                        }
                        2 => s.limits()?,
                        3 => {
                            s.valtype()?;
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
                    let (n, kind, idx) = (s.name()?, s.u8()?, s.uleb()?);
                    if kind == 0 {
                        export_names.entry(idx).or_insert(n);
                    }
                }
                ("export".into(), SectionKind::Other)
            }
            10 => {
                code_section = Some(sections.len());
                for _ in 0..s.uleb()? {
                    let size = s.uleb()?;
                    s.bytes(size)?;
                    bodies.push(size);
                }
                ("code".into(), SectionKind::Code)
            }
            11 => {
                data_section = Some(sections.len());
                segments = s.uleb()?;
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
            let name = names.get(&idx).or_else(|| export_names.get(&idx)).cloned().unwrap_or_else(|| format!("{unnamed}func[{idx}]"));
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
    let note = (code_section.is_some() && names.is_empty() && export_names.is_empty()).then(|| "no `name` section: functions are numbered".to_string());
    Ok(Binary { format: "WebAssembly".into(), arch: "wasm32".into(), file_size: 0, sections, symbols, note })
}

fn wasm_names(s: &mut Leb, names: &mut HashMap<u64, String>) -> Result<(), String> {
    while s.pos < s.d.len() {
        let (id, len) = (s.u8()?, s.uleb()?);
        let sub = s.bytes(len)?;
        if id == 1 {
            let mut f = Leb { d: sub, pos: 0 };
            for _ in 0..f.uleb()? {
                let (idx, n) = (f.uleb()?, f.name()?);
                names.insert(idx, n);
            }
        }
    }
    Ok(())
}

fn wasm_linking(s: &mut Leb, names: &mut HashMap<u64, String>, data_syms: &mut Vec<(String, u64, u64)>) -> Result<(), String> {
    const UNDEFINED: u64 = 0x10;
    const EXPLICIT_NAME: u64 = 0x40;
    s.uleb()?;
    while s.pos < s.d.len() {
        let (ty, len) = (s.u8()?, s.uleb()?);
        let sub = s.bytes(len)?;
        if ty != 8 {
            continue;
        }
        let mut t = Leb { d: sub, pos: 0 };
        for _ in 0..t.uleb()? {
            let (kind, flags) = (t.u8()?, t.uleb()?);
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
                        if flags & 0x3 == 0x3 {
                            // WASM_SYM_BINDING_COMMON: size + 1-byte alignment.
                            t.uleb()?;
                            t.u8()?;
                        } else {
                            let (seg, _, size) = (t.uleb()?, t.uleb()?, t.uleb()?);
                            data_syms.push((n, seg, size));
                        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn push_leb(out: &mut Vec<u8>, mut n: usize) {
        loop {
            let b = (n & 0x7f) as u8;
            n >>= 7;
            out.push(if n == 0 { b } else { b | 0x80 });
            if n == 0 {
                return;
            }
        }
    }

    fn push_sec(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
        out.push(id);
        push_leb(out, payload.len());
        out.extend_from_slice(payload);
    }

    fn sym_pairs(bin: &Binary) -> Vec<(&str, u64)> {
        bin.symbols.iter().map(|s| (s.name.as_str(), s.size)).collect()
    }

    #[test]
    fn wasm_function_sizes_exclude_leb_prefix() {
        let mut w = b"\0asm\x01\0\0\0".to_vec();
        w.extend_from_slice(&[1, 4, 1, 0x60, 0, 0, 3, 3, 2, 0, 0]);
        let mut code = vec![2u8];
        for nops in [0usize, 128] {
            let mut b = vec![0u8];
            b.extend(std::iter::repeat_n(0x01, nops));
            b.push(0x0b);
            push_leb(&mut code, b.len());
            code.extend_from_slice(&b);
        }
        push_sec(&mut w, 10, &code);
        let bin = parse(&w).unwrap();
        assert_eq!(bin.symbols.iter().map(|s| s.size).collect::<Vec<_>>(), [2, 130]);
        assert_eq!(bin.sections.last().unwrap().kind, SectionKind::Code);
    }

    #[test]
    fn wasm_ref_type_imports_and_common_linking_symbols() {
        // Ref-type `(ref null 0)` global/table imports followed by a function import and named defined fn.
        let mut w = b"\0asm\x01\0\0\0".to_vec();
        w.extend_from_slice(&[1, 4, 1, 0x60, 0, 0]);
        let mut imp = vec![3u8];
        let entries: &[&[u8]] = &[
            &[3, b'e', b'n', b'v', 1, b'g', 3, 0x63, 0, 0],
            &[3, b'e', b'n', b'v', 1, b't', 1, 0x63, 0, 0, 1],
            &[3, b'e', b'n', b'v', 1, b'f', 0, 0],
        ];
        for entry in entries {
            imp.extend_from_slice(entry);
        }
        push_sec(&mut w, 2, &imp);
        w.extend_from_slice(&[3, 2, 1, 0, 10, 4, 1, 2, 0, 0x0b]);
        let mut name = b"\x04name\x01".to_vec();
        push_leb(&mut name, 8);
        name.extend_from_slice(b"\x01\x01\x05named");
        push_sec(&mut w, 0, &name);
        assert_eq!(sym_pairs(&parse(&w).unwrap()), [("named", 2)]);

        // Linking symbol table: common data symbol between two functions must not corrupt subsequent entries.
        let mut w = b"\0asm\x01\0\0\0".to_vec();
        w.extend_from_slice(&[1, 4, 1, 0x60, 0, 0, 3, 3, 2, 0, 0, 10, 7, 2, 2, 0, 0x0b, 2, 0, 0x0b]);
        let syms = b"\x03\x00\x00\x00\x05first\x01\x03\x06common\x04\x02\x00\x00\x01\x06second";
        let mut payload = b"\x07linking\x02\x08".to_vec();
        push_leb(&mut payload, syms.len());
        payload.extend_from_slice(syms);
        push_sec(&mut w, 0, &payload);
        assert_eq!(sym_pairs(&parse(&w).unwrap()), [("first", 2), ("second", 2)]);
    }
}
