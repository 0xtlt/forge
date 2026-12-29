//! Layout-preserving arm64 edits for verified one-image links. Only the
//! 16 immediate bits of an unrelocated MOVZ or opted-in MOVK contribute
//! to the generic immediate mask.
//! Each front-end validates its own symbol, object, dependencies and signer.

use object::{Object, ObjectSection, ObjectSymbol};

const MASK: u32 = 0xffff << 5;

/// Keep opcode, register, shift and register width fixed.
pub(crate) fn move_key(word: u32, movk: bool) -> Option<u32> {
    let opcode = word & 0x7f80_0000;
    let wide = word >> 31 != 0 || word & (1 << 22) == 0;
    (wide && (opcode == 0x5280_0000 || movk && opcode == 0x7280_0000)).then_some(word & !MASK)
}

/// Locate the complete input code at one aligned text definition.
pub(crate) fn text_offset(image: &[u8], name: &[u8], size: usize) -> Option<usize> {
    let file = object::File::parse(image).ok()?;
    let mut symbols = file.symbols().filter(|s| s.name_bytes().ok() == Some(name));
    let sym = symbols.next()?;
    if symbols.next().is_some() || !sym.is_definition() || sym.kind() != object::SymbolKind::Text {
        return None;
    }
    let section = file.section_by_index(sym.section_index()?).ok()?;
    if section.name().ok()? != "__text" || section.kind() != object::SectionKind::Text {
        return None;
    }
    let (base, length) = section.file_range()?;
    let offset = sym.address().checked_sub(section.address())?;
    if offset.checked_add(size as u64)? > length {
        return None;
    }
    let base = usize::try_from(base.checked_add(offset)?).ok()?;
    if !base.is_multiple_of(4) || image.get(base..base.checked_add(size)?).is_none() {
        return None;
    }
    Some(base)
}

#[derive(PartialEq, Eq)]
pub(crate) struct Immediates {
    size: usize,
    // Byte offsets within the entry point, and complete new ARM64 instructions.
    moves: Vec<(usize, u32)>,
}

impl Immediates {
    /// Mask eligible fields for the layout key, remembering the actual new
    /// words. The caller must hash every other byte of the input object.
    pub(crate) fn mask(text: &mut [u8], protected: &[bool]) -> Option<Self> {
        Self::mask_moves(text, protected, false)
    }

    /// The Go linker also copies MOVK instructions verbatim. Keep each
    /// opcode, destination register, shift and register width fixed.
    pub(crate) fn mask_with_movk(text: &mut [u8], protected: &[bool]) -> Option<Self> {
        Self::mask_moves(text, protected, true)
    }

    fn mask_moves(text: &mut [u8], protected: &[bool], keep: bool) -> Option<Self> {
        if text.len() != protected.len() || !text.len().is_multiple_of(4) || text.len() > 64 << 10 {
            return None;
        }
        let mut moves = Vec::new();
        for (i, chunk) in text.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let word = u32::from_le_bytes(*chunk);
            let at = i * 4;
            if let Some(key) = move_key(word, keep)
                && !protected[at..at + 4].contains(&true)
            {
                moves.push((at, word));
                *chunk = key.to_le_bytes();
            }
        }
        (!moves.is_empty()).then_some(Self { size: text.len(), moves })
    }

    /// Find exactly one matching text definition. At save time every
    /// eligible word must equal the corresponding word in the linked image.
    /// On reuse, only its immediate field may have changed.
    pub(crate) fn changes(&self, image: &[u8], name: &[u8]) -> Option<Vec<(usize, u32)>> {
        let base = text_offset(image, name, self.size)?;
        let mut changes = Vec::new();
        for &(offset, word) in &self.moves {
            let at = base + offset;
            let old = u32::from_le_bytes(image.get(at..at + 4)?.try_into().ok()?);
            if (word ^ old) & !MASK != 0 {
                return None;
            }
            if old != word {
                changes.push((at, word));
            }
        }
        Some(changes)
    }
}

#[test]
fn mask_only_unrelocated_movz_immediates() {
    let code = [0x5283778cu32, 0x5283778c, 0xd280000b, 0x72a0004a, 0x91000400];
    let mut bytes = code.map(u32::to_le_bytes).as_flattened().to_vec();
    let mut protected = [false; 20];
    protected[6] = true;
    let words = Immediates::mask(&mut bytes, &protected).unwrap();
    assert_eq!(words.moves, [(0, code[0]), (8, code[2])]);
    assert_eq!(bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect::<Vec<_>>(), [0x5280000c, code[1], 0xd280000b, code[3], code[4]]);
    assert!(Immediates::mask(&mut bytes, &[true; 20]).is_none());
    assert!(Immediates::mask(&mut bytes[..17], &[false; 17]).is_none());
    assert!(words.changes(&bytes, b"_main").is_none());
}

#[test]
fn keep_movk_shift_register_and_relocation_bytes() {
    let code = [0x72a0_004au32, 0x72c0_004a, 0xf2e5_5224, 0xf2a0_1234, 0x9280_0000];
    let mut bytes = code.map(u32::to_le_bytes).as_flattened().to_vec();
    let mut mask = [false; 20];
    mask[14] = true;
    assert!(Immediates::mask(&mut bytes, &mask).is_none());
    let words = Immediates::mask_with_movk(&mut bytes, &mask).unwrap();
    assert_eq!(words.moves, [(0, code[0]), (8, code[2])]);
    assert_eq!(bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect::<Vec<_>>(), [0x72a0_000a, code[1], 0xf2e0_0004, code[3], code[4]]);
}
