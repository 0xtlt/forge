//! ELF visibility is independent of binding, but the IR has no hidden import
//! and nothing protected. Preserve that distinction through optimization and
//! set it on the symbols that actually reached the object.
use rustc_hash::FxHashMap;

pub const STV_HIDDEN: u8 = 2;
pub const STV_PROTECTED: u8 = 3;

// Both supported ELF targets use little-endian ELF64. Only process the
// in-memory relocatable object just produced by the compiler.
pub fn set_visibilities(obj: &mut [u8], names: &FxHashMap<String, u8>) -> Option<()> {
    const SHT_SYMTAB: u32 = 2;
    const SHDR: usize = 64;
    const SYM: usize = 24;
    let u32_at = |s: &[u8], i| u32::from_le_bytes(s[i..i + 4].try_into().unwrap());
    let offset = |s: &[u8]| u64::from_le_bytes(s[24..32].try_into().unwrap()) as usize;
    let size = |s: &[u8]| u64::from_le_bytes(s[32..40].try_into().unwrap()) as usize;

    let header = obj.get(..64)?;
    if &header[..6] != b"\x7fELF\x02\x01" {
        return None;
    }
    let shoff = u64::from_le_bytes(header[40..48].try_into().ok()?) as usize;
    let sections = obj.get(shoff..)?;
    let mut count = u16::from_le_bytes(header[60..62].try_into().ok()?) as usize;
    if count == 0 {
        count = size(sections.get(..SHDR)?);
    }
    let (headers, _) = sections.as_chunks::<SHDR>();
    let headers = headers.get(..count)?;
    let Some(table) = headers.iter().find(|&h| u32_at(h, 4) == SHT_SYMTAB) else {
        return Some(());
    };
    let strings = headers.get(u32_at(table, 40) as usize)?;
    let (strtab, strlen) = (offset(strings), size(strings));
    let (symtab, symlen) = (offset(table), size(table));
    for i in (symtab..symtab.checked_add(symlen)?).step_by(SYM) {
        let sym = obj.get(i..)?.get(..SYM)?;
        if sym[4] >> 4 == 0 {
            continue; // STB_LOCAL
        }
        let name = obj
            .get(strtab..)?
            .get(..strlen)?
            .get(u32_at(sym, 0) as usize..)?;
        let name = std::str::from_utf8(&name[..name.iter().position(|&b| b == 0)?]).ok()?;
        if let Some(visibility) = names.get(name) {
            obj[i + 5] = (sym[5] & !3) | visibility;
        }
    }
    Some(())
}
