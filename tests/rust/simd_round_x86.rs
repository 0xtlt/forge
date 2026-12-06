#[cfg(target_arch = "x86_64")]
mod x86 {
use std::{arch::x86_64::*, hint::black_box, mem::transmute};

const NEAREST: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
const DOWN: i32 = _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC;
const UP: i32 = _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC;
const ZERO: i32 = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC;

#[target_feature(enable = "sse4.1")]
unsafe fn ps(a: [f32; 4], b: [f32; 4]) -> [[u32; 4]; 8] {
    let (a, b): (__m128, __m128) = (transmute(a), transmute(b));
    [_mm_round_ps::<NEAREST>(a), _mm_round_ps::<DOWN>(a), _mm_round_ps::<UP>(a), _mm_round_ps::<ZERO>(a),
     _mm_round_ps::<_MM_FROUND_CUR_DIRECTION>(a), _mm_floor_ps(a), _mm_ceil_ss(a, b), _mm_round_ss::<ZERO>(a, b)]
        .map(|v| transmute(v))
}
#[target_feature(enable = "sse4.1")]
unsafe fn pd(a: [f64; 2], b: [f64; 2]) -> [[u64; 2]; 6] {
    let (a, b): (__m128d, __m128d) = (transmute(a), transmute(b));
    [_mm_round_pd::<NEAREST>(a), _mm_round_pd::<DOWN>(a), _mm_round_pd::<UP>(a), _mm_round_pd::<ZERO>(a),
     _mm_floor_sd(a, b), _mm_round_sd::<NEAREST>(a, b)]
        .map(|v| transmute(v))
}
#[target_feature(enable = "avx")]
unsafe fn avx(a: [f32; 8], b: [f64; 4]) -> ([u32; 8], [u64; 4]) {
    (transmute(_mm256_round_ps::<UP>(transmute(a))), transmute(_mm256_floor_pd(transmute(b))))
}

fn bits32(v: f32) -> u32 { v.to_bits() }
fn bits64(v: f64) -> u64 { v.to_bits() }

pub fn run() {
    let vals = [0.0, -0.0, 0.5, -0.5, 1.5, 2.5, -2.5, 0.49999997, 1e20, -3.7, 8388609.0, f64::INFINITY, f64::NEG_INFINITY];
    let mut hash = 0u64;
    let has41 = is_x86_feature_detected!("sse4.1");
    let has_avx = is_x86_feature_detected!("avx");
    for &v in &vals {
        let f = v as f32;
        let (a, b) = (black_box([f, -f, f * 3.0, 7.25]), black_box([-f + 0.25, 1.0, 2.0, 3.0]));
        if has41 {
            let r = unsafe { ps(a, b) };
            let modes: [fn(f32) -> f32; 4] = [f32::round_ties_even, f32::floor, f32::ceil, f32::trunc];
            for (m, round) in modes.iter().enumerate() {
                assert_eq!(r[m], a.map(|x| bits32(round(x))), "round_ps mode {m} {f}");
            }
            assert_eq!(r[4], a.map(|x| bits32(x.round_ties_even())), "round_ps cur {f}");
            assert_eq!(r[5], a.map(|x| bits32(x.floor())), "floor_ps {f}");
            assert_eq!(r[6], [bits32(b[0].ceil()), bits32(a[1]), bits32(a[2]), bits32(a[3])], "ceil_ss {f}");
            assert_eq!(r[7], [bits32(b[0].trunc()), bits32(a[1]), bits32(a[2]), bits32(a[3])], "round_ss {f}");
            let (x, y) = (black_box([v, -v * 0.75]), black_box([v - 0.5, 9.0]));
            let r = unsafe { pd(x, y) };
            let modes: [fn(f64) -> f64; 4] = [f64::round_ties_even, f64::floor, f64::ceil, f64::trunc];
            for (m, round) in modes.iter().enumerate() {
                assert_eq!(r[m], x.map(|z| bits64(round(z))), "round_pd mode {m} {v}");
            }
            assert_eq!(r[4], [bits64(y[0].floor()), bits64(x[1])], "floor_sd {v}");
            assert_eq!(r[5], [bits64(y[0].round_ties_even()), bits64(x[1])], "round_sd {v}");
            hash = r.iter().flatten().fold(hash, |h, &w| h.rotate_left(3) ^ w);
        }
        if has_avx {
            let a8 = black_box([f, -f, f * 0.5, -f * 0.5, 1.25, -1.25, f + 0.5, f - 0.5]);
            let d4 = black_box([v, -v, v * 0.5, -v * 0.5]);
            let (r, s) = unsafe { avx(a8, d4) };
            assert_eq!(r, a8.map(|x| bits32(x.ceil())), "mm256_round_ps {f}");
            assert_eq!(s, d4.map(|x| bits64(x.floor())), "mm256_floor_pd {v}");
            hash = s.iter().fold(hash, |h, &w| h.rotate_left(3) ^ w);
        }
    }
    // NaN stays NaN.
    if has41 {
        let r = unsafe { ps([f32::NAN; 4], [f32::NAN; 4]) };
        assert!(r.iter().flatten().all(|&w| f32::from_bits(w).is_nan()));
    }
    println!("round: {has41} {has_avx} {hash:016x}");
}
}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
