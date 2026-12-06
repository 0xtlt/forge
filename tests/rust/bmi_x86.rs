#[cfg(target_arch = "x86_64")]
mod x86 {
use std::{arch::x86_64::*, hint::black_box};

fn low(v: u64, n: u64, width: u64) -> u64 {
    if n >= width { v } else { v & ((1 << n) - 1) }
}
fn bextr(x: u64, ctl: u64, width: u64) -> u64 {
    let (start, len) = (ctl & 0xFF, (ctl >> 8) & 0xFF);
    low(if start >= width { 0 } else { x >> start }, len, width)
}
fn pdep(x: u64, mask: u64) -> u64 {
    let (mut r, mut k) = (0, 0);
    for i in 0..64 { if mask >> i & 1 != 0 { r |= (x >> k & 1) << i; k += 1; } }
    r
}
fn pext(x: u64, mask: u64) -> u64 {
    let (mut r, mut k) = (0, 0);
    for i in 0..64 { if mask >> i & 1 != 0 { r |= (x >> i & 1) << k; k += 1; } }
    r
}

#[target_feature(enable = "bmi1")]
unsafe fn bmi1(x: u64, ctl: u64) -> (u32, u64, u32, u64) {
    let (s, l) = ((ctl & 0xFF) as u32, ((ctl >> 8) & 0xFF) as u32);
    (_bextr2_u32(x as u32, ctl as u32), _bextr2_u64(x, ctl), _bextr_u32(x as u32, s, l), _bextr_u64(x, s, l))
}
#[target_feature(enable = "bmi2")]
unsafe fn bmi2(x: u64, m: u64) -> [u64; 6] {
    [_bzhi_u32(x as u32, m as u32) as u64, _bzhi_u64(x, m as u32),
     _pdep_u32(x as u32, m as u32) as u64, _pdep_u64(x, m),
     _pext_u32(x as u32, m as u32) as u64, _pext_u64(x, m)]
}

pub fn run() {
    let xs = [0, u64::MAX, 0x0123_4567_89AB_CDEF, 0x8000_0000_0000_0001, 0xF0F0_F0F0_0F0F_0F0F];
    let ctls = [0, 0x0000_0408, 0x0000_2004, 0x0000_FF00, 0x0000_401F, 0x0000_0820, 0x0000_0840,
        0x0000_10FF, 0x0000_3C3C, 0xDEAD_0000_0000_1003, 0x0000_0020, 0x0000_0040];
    let mut hash = 0u64;
    let has1 = is_x86_feature_detected!("bmi1");
    let has2 = is_x86_feature_detected!("bmi2");
    for &x in &xs {
        for &c in ctls.iter().chain(&xs) {
            if has1 {
                let (a, b, s, t) = unsafe { bmi1(black_box(x), black_box(c)) };
                let c32 = c & 0xFFFF_FFFF;
                assert_eq!(u64::from(a), bextr(x & 0xFFFF_FFFF, c32, 32), "bextr32 {x:#x} {c:#x}");
                assert_eq!(b, bextr(x, c, 64), "bextr64 {x:#x} {c:#x}");
                assert_eq!(s, a, "bextr32 split {x:#x} {c:#x}");
                assert_eq!(t, bextr(x, c & 0xFFFF, 64), "bextr64 split {x:#x} {c:#x}");
                hash = hash.rotate_left(5) ^ b;
            }
            if has2 {
                let r = unsafe { bmi2(black_box(x), black_box(c)) };
                let (x32, c32) = (x & 0xFFFF_FFFF, c & 0xFFFF_FFFF);
                let e = [low(x32, c32 & 0xFF, 32), low(x, c & 0xFF, 64),
                    pdep(x32, c32) & 0xFFFF_FFFF, pdep(x, c), pext(x32, c32), pext(x, c)];
                assert_eq!(r, e, "bmi2 {x:#x} {c:#x}");
                hash = r.iter().fold(hash, |h, &v| h.rotate_left(5) ^ v);
            }
        }
    }
    println!("bmi: {has1} {has2} {hash:016x}");
}
}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
