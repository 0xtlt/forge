//! Structural proof for replacing one Swift Mach-O object. Addresses in the
//! object and symbol table indices can move. Section-relative offsets, raw
//! addends, ordered relocation pairs and the names they bind cannot.
use crate::program::Symbols;
use object::macho::*;
use object::read::macho::{MachOFile64, Nlist};
use object::{Object, ObjectSection, ObjectSymbol, SymbolIndex};

pub fn metadata(name: &str) -> bool {
    ["__swift5_", "__objc_", "__constg_", "__cfstring"].iter().any(|prefix| name.starts_with(prefix))
}

pub fn requires_owner(name: &str) -> bool {
    metadata(name) && !matches!(name, "__objc_imageinfo" | "__swift5_entry" | "__swift5_typeref" | "__swift5_reflstr")
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type SectionName = ([u8; 16], [u8; 16]);

#[derive(PartialEq)]
struct Section<'a> {
    name: SectionName,
    align: u32,
    flags: u32,
    bytes: &'a [u8],
    relocations: Vec<(u32, u8, u8, &'a [u8])>,
}

#[derive(PartialEq)]
struct Metadata<'a> {
    sections: Vec<Section<'a>>,
    symbols: Vec<(&'a [u8], SectionName, u8, u16, u64)>,
    options: Vec<&'a [u8]>,
}

fn read(bytes: &[u8]) -> Result<Metadata<'_>> {
    let file = MachOFile64::<object::LittleEndian>::parse(bytes)?;
    let endian = file.endian();
    let header = file.macho_header();
    if !file.is_little_endian()
        || header.filetype.get(endian) != MH_OBJECT
        || header.cputype.get(endian) != CPU_TYPE_ARM64
        || header.cpusubtype.get(endian) != CPU_SUBTYPE_ARM64_ALL
    {
        return Err("expected an arm64 macOS object".into());
    }
    let table = file.macho_symbol_table();
    let mut sections = vec![];
    for section in file.sections() {
        if !metadata(section.name()?) {
            continue;
        }
        let raw = section.macho_section();
        let data = section.data()?;
        if data.len() as u64 != section.size() {
            return Err("missing metadata bytes".into());
        }
        let mut relocations = vec![];
        let mut pair = None;
        // With no relocations even an unaligned or unused reloff is valid.
        let entries = if raw.nreloc.get(endian) == 0 { &[][..] } else { section.macho_relocations()? };
        for &rel in entries {
            let r = rel.info(endian);
            if rel.r_scattered(endian, CPU_TYPE_ARM64)
                || !r.r_extern
                || r.r_pcrel
                || !matches!(r.r_length, 2 | 3)
                || u64::from(r.r_address) + (1 << r.r_length) > section.size()
            {
                return Err("local or unsupported metadata relocation".into());
            }
            let at = (r.r_address, r.r_length);
            match (pair.take(), r.r_type) {
                (None, ARM64_RELOC_SUBTRACTOR) => pair = Some(at),
                (Some(prev), ARM64_RELOC_UNSIGNED) if prev == at => {}
                (None, ARM64_RELOC_UNSIGNED) if r.r_length == 3 => {}
                _ => return Err("unknown metadata relocation or broken pair".into()),
            }
            let name = table.symbol(SymbolIndex(r.r_symbolnum as usize))?.name(endian, table.strings())?;
            if name.is_empty() {
                return Err("unnamed metadata relocation".into());
            }
            relocations.push((r.r_address, r.r_type, r.r_length, name));
        }
        if pair.is_some() {
            return Err("incomplete metadata relocation pair".into());
        }
        sections.push(Section {
            name: (raw.segname, raw.sectname),
            align: raw.align.get(endian),
            flags: raw.flags.get(endian),
            bytes: data,
            relocations,
        });
    }
    // Include the base of every alternate entry, even if it lives in an
    // ordinary __data or __const section.
    let alias_sections: std::collections::BTreeSet<_> =
        table.iter().filter(|s| s.n_desc(endian) & N_ALT_ENTRY != 0).map(|s| s.n_sect()).collect();
    let mut symbols = vec![];
    for symbol in table.iter() {
        let desc = symbol.n_desc(endian);
        if !symbol.is_definition() {
            if desc & N_ALT_ENTRY != 0 {
                return Err("unbound alternate entry".into());
            }
            continue;
        }
        let section = file.section_by_index(object::SectionIndex(symbol.n_sect() as usize))?;
        if !alias_sections.contains(&symbol.n_sect()) && !metadata(section.name()?) {
            continue;
        }
        let raw = section.macho_section();
        let offset = symbol
            .n_value(endian)
            .checked_sub(section.address())
            .filter(|&v| v <= section.size())
            .ok_or("invalid metadata offset")?;
        symbols.push((symbol.name(endian, table.strings())?, (raw.segname, raw.sectname), symbol.n_type(), desc, offset));
    }
    symbols.sort_unstable();
    let mut options = vec![];
    let mut commands = file.macho_load_commands()?;
    while let Some(command) = commands.next()? {
        if command.cmd() == LC_LINKER_OPTION {
            options.push(command.raw_data());
        }
    }
    Ok(Metadata { sections, symbols, options })
}

/// Require the address points described by the embedded IR to exist in the
/// native input. Even an identical pair of incomplete objects is unsafe.
pub fn check_aliases(bytes: &[u8], module: &forge_ir::Module) -> Result<()> {
    let file = MachOFile64::<object::LittleEndian>::parse(bytes)?;
    let named = |name: &str| {
        let name = format!("_{name}");
        file.symbol_by_name(&name).ok_or("missing Swift alias or base")
    };
    let actual = file.macho_symbol_table().iter().filter(|s| s.n_desc(file.endian()) & N_ALT_ENTRY != 0).count();
    if actual != module.decls.data_aliases.len() {
        return Err("unrepresented Swift alternate entry".into());
    }
    for alias in &module.decls.data_aliases {
        let symbol = named(&alias.name)?;
        let base = named(&module.decls.data(alias.target).name)?;
        if alias.linkage != forge_ir::Linkage::Hidden
            || alias.offset == 0
            || symbol.macho_symbol().n_desc(file.endian()) & N_ALT_ENTRY == 0
            || symbol.macho_symbol().n_type() & N_PEXT == 0
            || !base.is_definition()
            || base.section_index() != symbol.section_index()
            || base.address().checked_add(u64::from(alias.offset)) != Some(symbol.address())
        {
            return Err("unverified Swift data alias".into());
        }
    }
    Ok(())
}

pub fn validate(before: &[u8], after: &[u8]) -> Result<()> {
    validate_caller(before, after, true)
}

/// Compare metadata section bytes, attributes, relocations and alternate
/// entries, plus strong and weak definitions and special section sizes.
/// Only Swift callers must have metadata. Other data bytes are not compared.
pub fn validate_caller(before: &[u8], after: &[u8], swift: bool) -> Result<()> {
    let original = read(before)?;
    if swift && original.sections.is_empty() && original.symbols.is_empty() {
        return Err("missing Swift metadata".into());
    }
    if original != read(after)? {
        return Err("Swift metadata, relocations or alternate entries changed".into());
    }
    let definitions = |bytes| {
        let mut s = Symbols::read(bytes).ok_or("unreadable Swift symbols")?;
        s.strong.sort_unstable();
        s.weak.sort_unstable();
        Ok::<_, &'static str>((s.strong, s.weak, s.sections))
    };
    if definitions(before)? != definitions(after)? {
        return Err("Swift definitions or sections changed".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use object::write::{Object as Writer, Relocation, Symbol, SymbolSection};
    use object::{Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags, SymbolKind, SymbolScope};

    fn fixture(target: usize, desc: u16) -> Vec<u8> {
        let mut obj = Writer::new(BinaryFormat::MachO, Architecture::Aarch64, Endianness::Little);
        let section = obj.add_section(b"__DATA".to_vec(), b"__objc_const".to_vec(), SectionKind::Data);
        obj.append_section_data(section, &[0; 24], 8);
        let names = ["first", "second"].map(|name| {
            obj.add_symbol(Symbol {
                name: name.into(),
                value: 0,
                size: 0,
                kind: SymbolKind::Data,
                scope: SymbolScope::Unknown,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            })
        });
        obj.add_symbol(Symbol {
            name: b"point".to_vec(),
            value: 16,
            size: 8,
            kind: SymbolKind::Data,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(section),
            flags: SymbolFlags::MachO { n_desc: desc },
        });
        obj.add_relocation(
            section,
            Relocation {
                offset: 0,
                symbol: names[target],
                addend: 0,
                flags: RelocationFlags::MachO { r_type: ARM64_RELOC_UNSIGNED, r_pcrel: false, r_length: 3 },
            },
        )
        .unwrap();
        let info = obj.add_section(b"__DATA".to_vec(), b"__objc_imageinfo".to_vec(), SectionKind::Data);
        obj.append_section_data(info, &[0; 8], 4);
        obj.write().unwrap()
    }

    #[test]
    fn metadata_without_relocations_still_preserves_its_bytes() {
        let mut bytes = fixture(0, 0);
        let file = MachOFile64::<object::LittleEndian>::parse(&*bytes).unwrap();
        let section = file.section_by_name("__objc_imageinfo").unwrap();
        let offset = section.file_range().unwrap().0 as usize;
        let raw = section.macho_section();
        assert_eq!(raw.nreloc.get(file.endian()), 0);
        // An unused offset need not even point into the file.
        let at = std::ptr::from_ref(&raw.reloff) as usize - bytes.as_ptr() as usize;
        bytes[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        validate(&bytes, &bytes).unwrap();
        let mut changed = bytes.clone();
        changed[offset] ^= 1;
        assert!(validate(&bytes, &changed).is_err());
    }

    #[test]
    fn rejects_metadata_drift_and_unsupported_relocations() {
        let old = fixture(0, N_ALT_ENTRY);
        validate(&old, &old).unwrap();
        let file = MachOFile64::<object::LittleEndian>::parse(&*old).unwrap();
        let section = file.sections().next().unwrap();
        let offset = section.file_range().unwrap().0 as usize;
        let reloc = section.macho_section().reloff.get(file.endian()) as usize;
        let mut changed = old.clone();
        changed[offset + 8] ^= 1;
        for new in [changed, fixture(1, N_ALT_ENTRY), fixture(0, 0)] {
            assert!(validate(&old, &new).is_err());
        }
        // Identical undecoded inputs must also fail.
        for mask in [0x08, 0xf0] {
            let mut bad = old.clone();
            bad[reloc + 7] ^= mask;
            assert!(validate(&bad, &bad).is_err());
        }
    }
}
