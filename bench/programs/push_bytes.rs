//! Byte-at-a-time output into a `Vec<u8>`, the way serde serializers write a
//! `[u8]` that is not `serde_bytes` (postcard, bincode): one `push` per
//! element, through `&mut Vec<u8>` and through the `&mut &mut Serializer`
//! of `impl SerializeSeq for &mut Serializer`. The `len` of the vector
//! should stay in a register from one `push` to the next.

use std::hint::black_box;

pub struct Serializer {
    pub out: Vec<u8>,
}

impl Serializer {
    #[inline]
    fn push(&mut self, b: u8) -> Result<(), ()> {
        self.out.push(b);
        Ok(())
    }

    #[inline]
    fn varint(&mut self, mut v: u64) -> Result<(), ()> {
        while v >= 0x80 {
            self.push(v as u8 | 0x80)?;
            v >>= 7;
        }
        self.push(v as u8)
    }
}

#[inline(never)]
fn seq(s: &mut &mut Serializer, data: &[u8]) -> Result<(), ()> {
    s.varint(data.len() as u64)?;
    for b in data {
        s.push(*b)?;
    }
    Ok(())
}

#[inline(never)]
fn extend(v: &mut Vec<u8>, data: &[u8]) {
    for &b in data {
        v.push(b);
    }
}

#[inline(never)]
fn varints(s: &mut &mut Serializer, data: &[u64]) -> Result<(), ()> {
    for &x in data {
        s.varint(x)?;
    }
    Ok(())
}

fn main() {
    let bytes: Vec<u8> = (0..4096u32).map(|x| (x.wrapping_mul(2654435761) >> 24) as u8).collect();
    let words: Vec<u64> = (0..1024u64).map(|x| x.wrapping_mul(0x9E3779B97F4A7C15) >> (x % 60)).collect();
    let mut sum = 0u64;
    let mut s = Serializer { out: Vec::new() };
    let mut v = Vec::new();
    for round in 0..60_000u64 {
        s.out.clear();
        v.clear();
        let mut r = &mut s;
        seq(black_box(&mut r), black_box(&bytes)).unwrap();
        varints(black_box(&mut r), black_box(&words)).unwrap();
        extend(black_box(&mut v), black_box(&bytes));
        let k = (round as usize * 31) % s.out.len();
        sum = sum.wrapping_mul(31).wrapping_add(s.out[k] as u64 + v[k % v.len()] as u64 + s.out.len() as u64);
    }
    println!("{sum}");
}
