#[cfg(target_arch = "x86_64")]
mod x86 {
use std::{arch::x86_64::*, hint::black_box, mem::transmute};

// Predicate p (0..32) on one pair; 16..32 repeat 0..16 (signalling only).
fn model(a: f64, b: f64, p: i32) -> bool {
    let uno = a.is_nan() || b.is_nan();
    match p & 15 {
        0 => a == b, 1 => a < b, 2 => a <= b, 3 => uno,
        4 => !(a == b), 5 => !(a < b), 6 => !(a <= b), 7 => !uno,
        8 => uno || a == b, 9 => !(a >= b), 10 => !(a > b), 11 => false,
        12 => !uno && a != b, 13 => a >= b, 14 => a > b, _ => true,
    }
}

macro_rules! all_predicates {
    ($f:ident, $a:expr, $b:expr) => {
        [$f::<0>($a, $b), $f::<1>($a, $b), $f::<2>($a, $b), $f::<3>($a, $b), $f::<4>($a, $b), $f::<5>($a, $b),
         $f::<6>($a, $b), $f::<7>($a, $b), $f::<8>($a, $b), $f::<9>($a, $b), $f::<10>($a, $b), $f::<11>($a, $b),
         $f::<12>($a, $b), $f::<13>($a, $b), $f::<14>($a, $b), $f::<15>($a, $b), $f::<16>($a, $b), $f::<17>($a, $b),
         $f::<18>($a, $b), $f::<19>($a, $b), $f::<20>($a, $b), $f::<21>($a, $b), $f::<22>($a, $b), $f::<23>($a, $b),
         $f::<24>($a, $b), $f::<25>($a, $b), $f::<26>($a, $b), $f::<27>($a, $b), $f::<28>($a, $b), $f::<29>($a, $b),
         $f::<30>($a, $b), $f::<31>($a, $b)]
    };
}

#[target_feature(enable = "avx")]
unsafe fn ps256(a: [f32; 8], b: [f32; 8]) -> [[u32; 8]; 32] {
    let (a, b): (__m256, __m256) = (transmute(a), transmute(b));
    all_predicates!(_mm256_cmp_ps, a, b).map(|v| transmute(v))
}
#[target_feature(enable = "avx")]
unsafe fn pd256(a: [f64; 4], b: [f64; 4]) -> [[u64; 4]; 32] {
    let (a, b): (__m256d, __m256d) = (transmute(a), transmute(b));
    all_predicates!(_mm256_cmp_pd, a, b).map(|v| transmute(v))
}
#[target_feature(enable = "avx")]
unsafe fn ps128(a: [f32; 4], b: [f32; 4]) -> ([[u32; 4]; 32], [[u32; 4]; 32]) {
    let (a, b): (__m128, __m128) = (transmute(a), transmute(b));
    (all_predicates!(_mm_cmp_ps, a, b).map(|v| transmute(v)), all_predicates!(_mm_cmp_ss, a, b).map(|v| transmute(v)))
}
#[target_feature(enable = "avx")]
unsafe fn pd128(a: [f64; 2], b: [f64; 2]) -> ([[u64; 2]; 32], [[u64; 2]; 32]) {
    let (a, b): (__m128d, __m128d) = (transmute(a), transmute(b));
    (all_predicates!(_mm_cmp_pd, a, b).map(|v| transmute(v)), all_predicates!(_mm_cmp_sd, a, b).map(|v| transmute(v)))
}

pub fn run() {
    if !is_x86_feature_detected!("avx") {
        println!("avx cmp: skipped");
        return;
    }
    let vals = [0.0, -0.0, 1.0, -1.0, 2.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
    let mut hash = 0u64;
    for &x in &vals { for &y in &vals {
        let a8 = black_box([x, y, 1.0, f64::NAN, x, -x, 0.5, y].map(|v| v as f32));
        let b8 = black_box([y, x, f64::NAN, 1.0, x, y, 0.5, -y].map(|v| v as f32));
        let mask32 = |c: bool| if c { u32::MAX } else { 0 };
        let mask64 = |c: bool| if c { u64::MAX } else { 0 };
        let r = unsafe { ps256(a8, b8) };
        for p in 0..32 {
            assert_eq!(r[p as usize], std::array::from_fn(|i| mask32(model(a8[i].into(), b8[i].into(), p))), "cmp_ps256 p={p} {x} {y}");
        }
        let (a4, b4) = (black_box([x, y, f64::NAN, -x]), black_box([y, x, 3.0, -y]));
        let r = unsafe { pd256(a4, b4) };
        for p in 0..32 {
            assert_eq!(r[p as usize], std::array::from_fn(|i| mask64(model(a4[i], b4[i], p))), "cmp_pd256 p={p} {x} {y}");
            hash = r[p as usize].iter().fold(hash, |h, &w| h.rotate_left(1) ^ w);
        }
        let (a, b) = ([a8[0], a8[1], a8[2], a8[3]], [b8[0], b8[1], b8[2], b8[3]]);
        let (packed, scalar) = unsafe { ps128(a, b) };
        for p in 0..32 {
            let e: [u32; 4] = std::array::from_fn(|i| mask32(model(a[i].into(), b[i].into(), p)));
            assert_eq!(packed[p as usize], e, "cmp_ps p={p} {x} {y}");
            assert_eq!(scalar[p as usize], [e[0], a[1].to_bits(), a[2].to_bits(), a[3].to_bits()], "cmp_ss p={p} {x} {y}");
        }
        let (a, b) = ([a4[0], a4[1]], [b4[0], b4[1]]);
        let (packed, scalar) = unsafe { pd128(a, b) };
        for p in 0..32 {
            let e: [u64; 2] = std::array::from_fn(|i| mask64(model(a[i], b[i], p)));
            assert_eq!(packed[p as usize], e, "cmp_pd p={p} {x} {y}");
            assert_eq!(scalar[p as usize], [e[0], a[1].to_bits()], "cmp_sd p={p} {x} {y}");
        }
    }}
    println!("avx cmp: {hash:016x}");
}
}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
