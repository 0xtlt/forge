#[cfg(target_arch = "x86_64")]
mod x86 {
use std::{arch::x86_64::*, hint::black_box, mem::transmute};

#[target_feature(enable = "sse4.1")]
unsafe fn dpps(a: [f32; 4], b: [f32; 4]) -> [[u32; 4]; 4] {
    let (a, b): (__m128, __m128) = (transmute(a), transmute(b));
    [_mm_dp_ps::<0xFF>(a, b), _mm_dp_ps::<0x31>(a, b), _mm_dp_ps::<0xA6>(a, b), _mm_dp_ps::<0x0F>(a, b)]
        .map(|v| transmute(v))
}
#[target_feature(enable = "sse4.1")]
unsafe fn dppd(a: [f64; 2], b: [f64; 2]) -> [[u64; 2]; 3] {
    let (a, b): (__m128d, __m128d) = (transmute(a), transmute(b));
    [_mm_dp_pd::<0x33>(a, b), _mm_dp_pd::<0x12>(a, b), _mm_dp_pd::<0x21>(a, b)].map(|v| transmute(v))
}
#[target_feature(enable = "sse4.1")]
unsafe fn insertps(a: [f32; 4], b: [f32; 4]) -> [[u32; 4]; 4] {
    let (a, b): (__m128, __m128) = (transmute(a), transmute(b));
    [_mm_insert_ps::<0x00>(a, b), _mm_insert_ps::<0xD0>(a, b), _mm_insert_ps::<0x65>(a, b), _mm_insert_ps::<0x3E>(a, b)]
        .map(|v| transmute(v))
}
#[target_feature(enable = "avx")]
unsafe fn vdpps(a: [f32; 8], b: [f32; 8]) -> [u32; 8] {
    transmute(_mm256_dp_ps::<0x7D>(transmute(a), transmute(b)))
}
#[target_feature(enable = "sse2")]
unsafe fn cvtsd2ss(a: [f32; 4], b: [f64; 2]) -> [u32; 4] {
    transmute(_mm_cvtsd_ss(transmute(a), transmute(b)))
}

fn bits(v: f32) -> u32 { v.to_bits() }

/// The instruction's order: (p0 + p1) + (p2 + p3), masked lanes +0.0.
fn dot4(a: &[f32], b: &[f32], imm: u32) -> [u32; 4] {
    let p: Vec<f32> = (0..4).map(|k| if imm >> (4 + k) & 1 != 0 { a[k] * b[k] } else { 0.0 }).collect();
    let s = (p[0] + p[1]) + (p[2] + p[3]);
    std::array::from_fn(|k| bits(if imm >> k & 1 != 0 { s } else { 0.0 }))
}
fn dot2(a: [f64; 2], b: [f64; 2], imm: u32) -> [u64; 2] {
    let p: Vec<f64> = (0..2).map(|k| if imm >> (4 + k) & 1 != 0 { a[k] * b[k] } else { 0.0 }).collect();
    let s = p[0] + p[1];
    std::array::from_fn(|k| (if imm >> k & 1 != 0 { s } else { 0.0 }).to_bits())
}
fn insert(a: [f32; 4], b: [f32; 4], imm: u32) -> [u32; 4] {
    let mut r = a;
    r[(imm >> 4 & 3) as usize] = b[(imm >> 6) as usize];
    std::array::from_fn(|k| bits(if imm >> k & 1 != 0 { 0.0 } else { r[k] }))
}

pub fn run() {
    let vals = [0.0, -0.0, 1.5, -2.25, 1e30, -1e-30, 3.4e38, 1.0e-45, f64::INFINITY, 0.1, 16777217.0, 1e300];
    let mut hash = 0u64;
    let has41 = is_x86_feature_detected!("sse4.1");
    let has_avx = is_x86_feature_detected!("avx");
    for &v in &vals {
        let f = v as f32;
        let a = black_box([f, -f * 0.5, 3.0, f + 1.0]);
        let b = black_box([1.25, f, -f, 7.0]);
        let r = unsafe { cvtsd2ss(a, black_box([v, -v])) };
        assert_eq!(r, [bits(v as f32), bits(a[1]), bits(a[2]), bits(a[3])], "cvtsd2ss {v}");
        hash = r.iter().fold(hash, |h, &w| h.rotate_left(5) ^ w as u64);
        if has41 {
            let r = unsafe { dpps(a, b) };
            for (i, imm) in [0xFF, 0x31, 0xA6, 0x0F].into_iter().enumerate() {
                assert_eq!(r[i], dot4(&a, &b, imm), "dpps {imm:#x} {f}");
            }
            let (x, y) = (black_box([v, -v * 0.75]), black_box([v - 0.5, 9.0]));
            let r = unsafe { dppd(x, y) };
            for (i, imm) in [0x33, 0x12, 0x21].into_iter().enumerate() {
                assert_eq!(r[i], dot2(x, y, imm), "dppd {imm:#x} {v}");
            }
            hash = r.iter().flatten().fold(hash, |h, &w| h.rotate_left(5) ^ w);
            let r = unsafe { insertps(a, b) };
            for (i, imm) in [0x00, 0xD0, 0x65, 0x3E].into_iter().enumerate() {
                assert_eq!(r[i], insert(a, b, imm), "insertps {imm:#x} {f}");
            }
        }
        if has_avx {
            let a8 = black_box([f, 2.0, -f, 0.5, 1.0, f * 2.0, -3.0, f]);
            let b8 = black_box([3.0, f, 0.25, -f, f, -1.0, 2.0, 4.0]);
            let r = unsafe { vdpps(a8, b8) };
            let mut want = dot4(&a8[..4], &b8[..4], 0x7D).to_vec();
            want.extend(dot4(&a8[4..], &b8[4..], 0x7D));
            assert_eq!(r.to_vec(), want, "vdpps {f}");
            hash = r.iter().fold(hash, |h, &w| h.rotate_left(5) ^ w as u64);
        }
    }
    println!("dp/insertps: {has41} {has_avx} {hash:016x}");
}
}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
