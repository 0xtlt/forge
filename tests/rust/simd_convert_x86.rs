#[cfg(target_arch = "x86_64")]
mod x86 {
use std::arch::{asm, x86_64::*};
use std::hint::black_box;

#[inline(never)]
unsafe fn convert32(a: [u32; 4]) -> [[i32; 4]; 2] {
    let a = std::mem::transmute(a);
    [_mm_cvtps_epi32(a), _mm_cvttps_epi32(a)].map(|x| std::mem::transmute(x))
}
#[inline(never)]
unsafe fn convert64(a: [u64; 2]) -> [[i32; 4]; 2] {
    let a = std::mem::transmute(a);
    [_mm_cvtpd_epi32(a), _mm_cvttpd_epi32(a)].map(|x| std::mem::transmute(x))
}
unsafe fn mxcsr() -> u32 {
    let mut x = 0u32;
    asm!("stmxcsr [{p}]", p = in(reg) &mut x, options(nostack, preserves_flags));
    x
}
unsafe fn set_mxcsr(x: u32) {
    asm!("ldmxcsr [{p}]", p = in(reg) &x, options(nostack, preserves_flags));
}
fn expected(a: f64, mode: u32, trunc: bool) -> i32 {
    let x = if trunc { a.trunc() } else { match mode {
        0 => a.round_ties_even(), 1 => a.floor(), 2 => a.ceil(), _ => a.trunc(),
    }};
    if x.is_nan() || x < i32::MIN as f64 || x > i32::MAX as f64 { i32::MIN } else { x as i32 }
}
#[inline(never)]
unsafe fn packuswb(a: [i16; 8], b: [i16; 8]) -> [u8; 16] {
    std::mem::transmute(_mm_packus_epi16(std::mem::transmute(a), std::mem::transmute(b)))
}

fn check_packuswb() {
    let a = black_box([i16::MIN, -257, -1, 0, 1, 254, 255, 256]);
    let b = black_box([i16::MAX, 1024, 253, 7, 132, 254, 9, -300]);
    let expected = [0, 0, 0, 0, 1, 254, 255, 255, 255, 255, 253, 7, 132, 254, 9, 0];
    assert_eq!(unsafe { packuswb(a, b) }, expected);
    assert_eq!(unsafe { packuswb(b, a) }, std::array::from_fn(|i| expected[(i + 8) % 16]));
}

pub fn run() {
    check_packuswb();
    let values = [0., -0., 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 1.25, -1.25,
        i32::MIN as f64, i32::MAX as f64, 2147483648., -2147483649.,
        f64::INFINITY, f64::NEG_INFINITY, f64::NAN, f64::from_bits(0x7ff0000000000001)];
    let original = unsafe { mxcsr() };
    let mut hash = 0u64;
    for mode in 0..4 {
        unsafe { set_mxcsr((original & !0x6000) | (mode << 13)) };
        for &v in &values {
            let a32 = black_box([v as f32, 1.5, -2.5, -0.]);
            let a64 = black_box([v, -1.5]);
            let r32 = unsafe { convert32(a32.map(f32::to_bits)) };
            let r64 = unsafe { convert64(a64.map(f64::to_bits)) };
            for op in 0..2 {
                for i in 0..4 {
                    assert_eq!(r32[op][i], expected(a32[i] as f64, mode, op == 1), "f32 mode={mode} op={op}");
                    hash = hash.rotate_left(7) ^ r32[op][i] as u64;
                    let e = if i < 2 { expected(a64[i], mode, op == 1) } else { 0 };
                    assert_eq!(r64[op][i], e, "f64 mode={mode} op={op}");
                    hash = hash.rotate_left(7) ^ r64[op][i] as u64;
                }
            }
        }
    }
    unsafe { set_mxcsr(original) };
    println!("SSE conversions: {hash:016x}");
}

}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
