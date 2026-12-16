#[cfg(target_arch = "x86_64")]
mod x86 {
use std::{arch::x86_64::*, hint::black_box, mem::transmute};

#[inline(never)]
unsafe fn ops32(a: [u32; 4], b: [u32; 4]) -> [i32; 12] {
    let (a, b): (__m128, __m128) = (transmute(a), transmute(b));
    [_mm_comieq_ss(a, b), _mm_comilt_ss(a, b), _mm_comile_ss(a, b), _mm_comigt_ss(a, b), _mm_comige_ss(a, b), _mm_comineq_ss(a, b),
     _mm_ucomieq_ss(a, b), _mm_ucomilt_ss(a, b), _mm_ucomile_ss(a, b), _mm_ucomigt_ss(a, b), _mm_ucomige_ss(a, b), _mm_ucomineq_ss(a, b)]
}
#[inline(never)]
unsafe fn ops64(a: [u64; 2], b: [u64; 2]) -> [i32; 12] {
    let (a, b): (__m128d, __m128d) = (transmute(a), transmute(b));
    [_mm_comieq_sd(a, b), _mm_comilt_sd(a, b), _mm_comile_sd(a, b), _mm_comigt_sd(a, b), _mm_comige_sd(a, b), _mm_comineq_sd(a, b),
     _mm_ucomieq_sd(a, b), _mm_ucomilt_sd(a, b), _mm_ucomile_sd(a, b), _mm_ucomigt_sd(a, b), _mm_ucomige_sd(a, b), _mm_ucomineq_sd(a, b)]
}
// Ordered predicates are false for NaN; `neq` is true.
fn expected(a: f64, b: f64) -> [i32; 6] {
    [a == b, a < b, a <= b, a > b, a >= b, a != b].map(i32::from)
}
pub fn run() {
    let f32s = [0, 0x80000000, 1, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc12345, 0xff812345];
    let f64s = [0, 1 << 63, 1, 0x3ff0000000000000, 0xbff0000000000000, 0x7ff0000000000000,
        0xfff0000000000000, 0x7ff8123456789abc, 0xfff0123456789abc];
    let mut hash = 0u64;
    for &a in &f32s { for &b in &f32s {
        // The upper lanes must not matter.
        let r = unsafe { ops32(black_box([a, 0x7fc00000, 1, 2]), black_box([b, 3, 0x7fc00000, 4])) };
        let e = expected(f64::from(f32::from_bits(a)), f64::from(f32::from_bits(b)));
        assert_eq!(r[..6], e, "comiss {a:#x} {b:#x}");
        assert_eq!(r[6..], e, "ucomiss {a:#x} {b:#x}");
        hash = r.iter().fold(hash, |h, &v| h.rotate_left(1) ^ v as u64);
    }}
    for &a in &f64s { for &b in &f64s {
        let r = unsafe { ops64(black_box([a, 0x7ff8000000000000]), black_box([b, 5])) };
        let e = expected(f64::from_bits(a), f64::from_bits(b));
        assert_eq!(r[..6], e, "comisd {a:#x} {b:#x}");
        assert_eq!(r[6..], e, "ucomisd {a:#x} {b:#x}");
        hash = r.iter().fold(hash, |h, &v| h.rotate_left(1) ^ v as u64);
    }}
    println!("sse comi: {hash:016x}");
}
}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
