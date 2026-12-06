#[cfg(target_arch = "x86_64")]
mod x86 {
use std::{arch::x86_64::*, hint::black_box, mem::transmute};

#[target_feature(enable = "avx")]
unsafe fn ps(a: [f32; 8], b: [f32; 8]) -> ([[u32; 8]; 2], [[f32; 8]; 2], [[i32; 8]; 2]) {
    let (a, b): (__m256, __m256) = (transmute(a), transmute(b));
    ([transmute(_mm256_min_ps(a, b)), transmute(_mm256_max_ps(a, b))],
     [transmute(_mm256_rcp_ps(a)), transmute(_mm256_rsqrt_ps(a))],
     [transmute(_mm256_cvtps_epi32(a)), transmute(_mm256_cvttps_epi32(a))])
}
#[target_feature(enable = "avx")]
unsafe fn pd(a: [f64; 4], b: [f64; 4]) -> ([[u64; 4]; 2], [[i32; 4]; 2]) {
    let (a, b): (__m256d, __m256d) = (transmute(a), transmute(b));
    ([transmute(_mm256_min_pd(a, b)), transmute(_mm256_max_pd(a, b))],
     [transmute(_mm256_cvtpd_epi32(a)), transmute(_mm256_cvttpd_epi32(a))])
}

// MINPS/MAXPS: the second operand unless the comparison holds (so NaN or
// equal operands give the second one).
fn min_max(a: f64, b: f64, max: bool) -> bool {
    if max { a > b } else { a < b }
}
fn cvt(v: f64, truncate: bool) -> i32 {
    let r = if truncate { v.trunc() } else { v.round_ties_even() };
    if r.is_nan() || r < i32::MIN as f64 || r > i32::MAX as f64 { i32::MIN } else { r as i32 }
}

pub fn run() {
    if !is_x86_feature_detected!("avx") {
        println!("avx256 halves: skipped");
        return;
    }
    let vals = [0.0, -0.0, 1.5, -2.5, 3.7, 1e10, -1e10, 2147483647.0, -2147483648.5, f64::INFINITY, f64::NAN, 0.25];
    let mut hash = 0u64;
    for (k, &x) in vals.iter().enumerate() {
        let y = vals[(k + 5) % vals.len()];
        let a8: [f32; 8] = [x, y, -x, 0.5, y * 2.0, 4.0, x + 0.5, -y].map(|v| v as f32);
        let b8: [f32; 8] = [y, x, 0.0, -0.0, 1.0, f64::NAN, -x, y].map(|v| v as f32);
        let (mm, est, cv) = unsafe { ps(black_box(a8), black_box(b8)) };
        for (m, r) in mm.iter().enumerate() {
            let e: [u32; 8] = std::array::from_fn(|i| {
                if min_max(a8[i].into(), b8[i].into(), m == 1) { a8[i].to_bits() } else { b8[i].to_bits() }
            });
            assert_eq!(*r, e, "min/max ps op={m} {x} {y}");
        }
        for i in 0..8 {
            let (rcp, rsqrt) = (est[0][i], est[1][i]);
            let a = a8[i];
            let close = |got: f32, want: f32| got == want || (got.is_nan() && want.is_nan()) || ((got - want) / want).abs() < 1.0 / 2048.0;
            assert!(close(rcp, 1.0 / a), "rcp {a} {rcp}");
            assert!(close(rsqrt, 1.0 / a.sqrt()), "rsqrt {a} {rsqrt}");
            assert_eq!(cv[0][i], cvt(a.into(), false), "cvtps {a}");
            assert_eq!(cv[1][i], cvt(a.into(), true), "cvttps {a}");
        }
        let a4 = [x, -y, y + 0.5, -x * 3.0];
        let b4 = [y, x, f64::NAN, -x];
        let (mm, cv) = unsafe { pd(black_box(a4), black_box(b4)) };
        for (m, r) in mm.iter().enumerate() {
            let e: [u64; 4] = std::array::from_fn(|i| {
                if min_max(a4[i], b4[i], m == 1) { a4[i].to_bits() } else { b4[i].to_bits() }
            });
            assert_eq!(*r, e, "min/max pd op={m} {x} {y}");
            hash = r.iter().fold(hash, |h, &w| h.rotate_left(3) ^ w);
        }
        assert_eq!(cv[0], a4.map(|v| cvt(v, false)), "cvtpd {x} {y}");
        assert_eq!(cv[1], a4.map(|v| cvt(v, true)), "cvttpd {x} {y}");
        hash = cv.iter().flatten().fold(hash, |h, &w| h.rotate_left(3) ^ w as u32 as u64);
    }
    println!("avx256 halves: {hash:016x}");
}
}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
