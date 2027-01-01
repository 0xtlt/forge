//! Bounds-checked views of Go 1.27 cmd/internal/goobj objects. Offsets in
//! the header and string table are relative to the eight-byte magic.

use super::le;
use std::ops::Range;

pub(super) const MAGIC: &[u8] = b"\0go120ld";
pub(super) const SHORT: usize = 0x7fff_fffe;
pub(super) const HASHED: usize = 0x7fff_fffd;

pub(super) struct Object<'a> {
    pub data: &'a [u8],
    pub block: [usize; 19],
}

impl<'a> Object<'a> {
    pub fn parse(data: &'a [u8]) -> Option<Self> {
        data.strip_prefix(MAGIC)?;
        let mut block = [0; 19];
        for (i, start) in block.iter_mut().enumerate() {
            *start = le(data, 20 + i * 4)?;
        }
        if block[0] < 96 || !block.is_sorted() || block[18] != data.len() {
            return None;
        }
        for i in 3..7 {
            if !(block[i + 1] - block[i]).is_multiple_of(21) {
                return None;
            }
        }
        Some(Self { data, block })
    }

    pub fn section(&self, n: usize) -> &'a [u8] {
        &self.data[self.block[n]..self.block[n + 1]]
    }

    pub fn first(&self, block: usize) -> usize {
        (self.block[block] - self.block[3]) / 21
    }

    pub fn symbol(&self, i: usize) -> Option<&'a [u8]> {
        let start = self.block[3] + i * 21;
        self.data.get(..self.block[7])?.get(start..start + 21)
    }

    pub fn name(&self, sym: &[u8]) -> Option<Range<usize>> {
        let start = le(sym, 4)?;
        let end = start + le(sym, 0)?;
        (start >= 96 && end <= self.block[0]).then_some(start..end)
    }

    fn span(&self, i: usize, indices: usize, data: usize, stride: usize) -> Option<Range<usize>> {
        let offsets = self.section(indices);
        let start = self.block[data] + le(offsets, i * 4)? * stride;
        let end = self.block[data] + le(offsets, i * 4 + 4)? * stride;
        (start <= end && end <= self.block[data + 1]).then_some(start..end)
    }

    pub fn payload(&self, i: usize) -> Option<Range<usize>> {
        self.span(i, 13, 16, 1)
    }

    pub fn relocs(&self, i: usize) -> Option<&'a [[u8; 23]]> {
        Some(self.data.get(self.span(i, 11, 14, 23)?)?.as_chunks::<23>().0)
    }
}

pub(super) fn protected(size: usize, relocs: &[[u8; 23]]) -> Option<Vec<bool>> {
    let mut mask = vec![false; size];
    for r in relocs {
        let at = le(r, 0)?;
        mask.get_mut(at..at + usize::from(r[4]))?.fill(true);
    }
    Some(mask)
}

#[test]
fn relocation_boundaries_and_string_bounds() {
    let mut reloc = [0; 23];
    reloc[0] = 4;
    reloc[4] = 4;
    assert_eq!(protected(8, &[reloc]), Some(vec![false, false, false, false, true, true, true, true]));
    assert_eq!(protected(7, &[reloc]), None);
    reloc[..4].fill(0xff);
    assert_eq!(protected(7, &[reloc]), None);
    let obj = Object { data: &[], block: [100; 19] };
    assert_eq!(obj.name(&[4, 0, 0, 0, 96, 0, 0, 0]), Some(96..100));
    assert_eq!(obj.name(&[5, 0, 0, 0, 96, 0, 0, 0]), None);
    assert_eq!(obj.name(&[1, 0, 0, 0, 95, 0, 0, 0]), None);
}
