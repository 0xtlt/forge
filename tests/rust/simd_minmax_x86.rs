#[cfg(target_arch = "x86_64")]
mod x86 {
use std::arch::x86_64::*;
use std::hint::black_box;

#[inline(never)]
unsafe fn ops32(a: [u32; 4], b: [u32; 4]) -> [[u32; 4]; 4] {
    let (a, b) = (std::mem::transmute(a), std::mem::transmute(b));
    [_mm_min_ps(a, b), _mm_max_ps(a, b), _mm_min_ss(a, b), _mm_max_ss(a, b)]
        .map(|v| std::mem::transmute(v))
}
#[inline(never)]
unsafe fn ops64(a: [u64; 2], b: [u64; 2]) -> [[u64; 2]; 4] {
    let (a, b) = (std::mem::transmute(a), std::mem::transmute(b));
    [_mm_min_pd(a, b), _mm_max_pd(a, b), _mm_min_sd(a, b), _mm_max_sd(a, b)]
        .map(|v| std::mem::transmute(v))
}
pub fn run() {
    let f32s = [0, 0x80000000, 1, 0x80000001, 0x3f800000, 0xbf800000, 0x7f800000,
        0xff800000, 0x7fc12345, 0xffc54321, 0x7f812345, 0xff812345];
    let f64s = [0, 1 << 63, 1, (1 << 63) | 1, 0x3ff0000000000000, 0xbff0000000000000,
        0x7ff0000000000000, 0xfff0000000000000, 0x7ff8123456789abc,
        0xfff8abcdef012345, 0x7ff0123456789abc, 0xfff0123456789abc];
    let mut hash = 0u64;
    for &a in &f32s { for &b in &f32s {
        let aa = black_box([a, 0x80000000, 0x7f812345, 42]);
        let bb = black_box([b, 0, 0x7fc54321, 99]);
        let r = unsafe { ops32(aa, bb) };
        for (op, v) in r.into_iter().enumerate() { for i in 0..4 {
            let expected = if op >= 2 && i != 0 { aa[i] } else {
                let (a,b) = (f32::from_bits(aa[i]), f32::from_bits(bb[i]));
                if if op % 2 == 0 { a < b } else { a > b } { aa[i] } else { bb[i] }
            };
            assert_eq!(v[i], expected, "f32 op={op} lane={i}");
            hash = hash.rotate_left(7) ^ v[i] as u64;
        }}
    }}
    for &a in &f64s { for &b in &f64s {
        let aa = black_box([a, 0x7ff0123456789abc]);
        let bb = black_box([b, 0]);
        let r = unsafe { ops64(aa, bb) };
        for (op, v) in r.into_iter().enumerate() { for i in 0..2 {
            let expected = if op >= 2 && i != 0 { aa[i] } else {
                let (a,b) = (f64::from_bits(aa[i]), f64::from_bits(bb[i]));
                if if op % 2 == 0 { a < b } else { a > b } { aa[i] } else { bb[i] }
            };
            assert_eq!(v[i], expected, "f64 op={op} lane={i}");
            hash = hash.rotate_left(7) ^ v[i];
        }}
    }}
    println!("sse min/max: {hash:016x}");
}

}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
