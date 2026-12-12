// Byte multiplies, compare-select min/max, bitwise selects and zero tests
// of whole vectors, each checked against a scalar model and hashed for the
// comparison with LLVM (tests/run_simd_select_mul_test.sh):
// * every (u8, u8) and (i8, i8) product, through a vectorized loop and
//   through 16- and 32-byte `Simd` multiplies (`pmullw` pairs on x86-64);
// * `select(a cc b, a, b)` in every predicate and arm order, and `simd_max`
//   / `simd_min`, at the signed and unsigned lane boundaries (`pmaxsd`,
//   NEON `smax`, ...), and `_mm_max_epi32` and its kin on x86-64;
// * `vbslq_*` on AArch64 with masks of any bit pattern (`bsl`);
// * `_mm_testz_si128` / `_mm_testc_si128` / `_mm_testnzc_si128`, their
//   256-bit forms, and `any` / `all` of masks, on single bits at both ends
//   of every lane, as values and as branches (`ptest` on x86-64).
#![feature(portable_simd)]
#![allow(clippy::needless_range_loop)]

use std::hint::black_box;
use std::simd::prelude::*;

struct H(u64);

impl H {
    fn add(&mut self, x: u64) {
        self.0 = (self.0 ^ x).wrapping_mul(0x100_0000_01b3).rotate_left(17);
    }
    fn bytes(&mut self, b: &[u8]) {
        for c in b.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.add(u64::from_le_bytes(w));
        }
    }
}

// ------------------------------------------------------------ byte multiply

#[inline(never)]
fn mul_u8_loop(a: &[u8], b: &[u8], c: &mut [u8]) {
    for ((x, y), z) in a.iter().zip(b).zip(c.iter_mut()) {
        *z = x.wrapping_mul(*y);
    }
}

#[inline(never)]
fn mul_i8_loop(a: &[i8], b: &[i8], c: &mut [i8]) {
    for ((x, y), z) in a.iter().zip(b).zip(c.iter_mut()) {
        *z = x.wrapping_mul(*y);
    }
}

#[inline(never)]
fn mul_u8x16(a: u8x16, b: u8x16) -> u8x16 {
    a * b
}

#[inline(never)]
fn mul_i8x32(a: i8x32, b: i8x32) -> i8x32 {
    a * b
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
fn mul_u8x32_avx2(a: u8x32, b: u8x32) -> u8x32 {
    a * b
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
fn mul_u8_loop_avx2(a: &[u8], b: &[u8], c: &mut [u8]) {
    for ((x, y), z) in a.iter().zip(b).zip(c.iter_mut()) {
        *z = x.wrapping_mul(*y);
    }
}

fn byte_products(h: &mut H) {
    let n = 1 << 16;
    let a: Vec<u8> = (0..n).map(|i| (i >> 8) as u8).collect();
    let b: Vec<u8> = (0..n).map(|i| i as u8).collect();
    // The model: a 32-bit product, truncated, one pair at a time.
    let want: Vec<u8> = (0..n).map(|i| black_box(u32::from(a[i]) * u32::from(b[i])) as u8).collect();
    let mut c = vec![0u8; n];
    mul_u8_loop(&a, &b, &mut c);
    assert_eq!(c, want, "u8 loop");
    // Unaligned starts and every tail length.
    for off in [1, 3, 15, 17] {
        let mut c = vec![0u8; n - off];
        mul_u8_loop(&a[off..], &b[off..], &mut c);
        assert_eq!(c, want[off..], "u8 loop at {off}");
    }
    for len in 0..64 {
        let mut c = vec![0u8; len];
        mul_u8_loop(&a[1000..1000 + len], &b[1000..1000 + len], &mut c);
        assert_eq!(c, want[1000..1000 + len], "u8 loop of {len}");
    }
    let (ai, bi): (Vec<i8>, Vec<i8>) = (a.iter().map(|&x| x as i8).collect(), b.iter().map(|&x| x as i8).collect());
    let mut ci = vec![0i8; n];
    mul_i8_loop(&ai, &bi, &mut ci);
    for i in 0..n {
        assert_eq!(ci[i], black_box(i32::from(ai[i]) * i32::from(bi[i])) as i8, "i8 loop {} * {}", ai[i], bi[i]);
    }
    for i in (0..n).step_by(16) {
        let r = mul_u8x16(u8x16::from_slice(&a[i..]), u8x16::from_slice(&b[i..]));
        assert_eq!(r.as_array()[..], want[i..i + 16], "u8x16");
    }
    for i in (0..n).step_by(32) {
        let r = mul_i8x32(i8x32::from_slice(&ai[i..]), i8x32::from_slice(&bi[i..]));
        for k in 0..32 {
            assert_eq!(r[k] as u8, want[i + k], "i8x32");
        }
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        for i in (0..n).step_by(32) {
            let r = unsafe { mul_u8x32_avx2(u8x32::from_slice(&a[i..]), u8x32::from_slice(&b[i..])) };
            assert_eq!(r.as_array()[..], want[i..i + 32], "u8x32 avx2");
        }
        let mut c = vec![0u8; n - 5];
        unsafe { mul_u8_loop_avx2(&a[5..], &b[5..], &mut c) };
        assert_eq!(c, want[5..], "u8 loop avx2");
    }
    h.bytes(&c);
    h.bytes(&ci.iter().map(|&x| x as u8).collect::<Vec<_>>());
    println!("byte products: every (u8, u8) and (i8, i8) pair");
}

// ------------------------------------------------------------ min / max

/// Every pair of `edges`, packed `N` to a vector.
fn pairs<T: Copy + Default, const N: usize>(edges: &[T]) -> Vec<([T; N], [T; N])> {
    let all: Vec<(T, T)> = edges.iter().flat_map(|&x| edges.iter().map(move |&y| (x, y))).collect();
    all.chunks(N)
        .map(|c| {
            let (mut a, mut b) = ([T::default(); N], [T::default(); N]);
            for (k, &(x, y)) in c.iter().enumerate() {
                a[k] = x;
                b[k] = y;
            }
            (a, b)
        })
        .collect()
}

macro_rules! minmax {
    ($name:ident, $t:ty, $n:literal, $edges:expr) => {
        #[inline(never)]
        fn $name(h: &mut H) {
            #[inline(never)]
            fn ops(a: Simd<$t, $n>, b: Simd<$t, $n>) -> [Simd<$t, $n>; 14] {
                [
                    a.simd_max(b),
                    a.simd_min(b),
                    a.simd_gt(b).select(a, b),
                    a.simd_ge(b).select(a, b),
                    a.simd_lt(b).select(a, b),
                    a.simd_le(b).select(a, b),
                    a.simd_gt(b).select(b, a),
                    a.simd_ge(b).select(b, a),
                    a.simd_lt(b).select(b, a),
                    a.simd_le(b).select(b, a),
                    b.simd_gt(a).select(a, b),
                    b.simd_le(a).select(a, b),
                    a.simd_eq(b).select(a, b),
                    a.simd_ne(b).select(a, b),
                ]
            }
            let edges: &[$t] = &$edges;
            for (x, y) in pairs::<$t, $n>(edges) {
                let r = ops(Simd::from_array(black_box(x)), Simd::from_array(black_box(y)));
                for k in 0..$n {
                    let (a, b) = (black_box(x[k]), black_box(y[k]));
                    let want = [
                        a.max(b),
                        a.min(b),
                        if a > b { a } else { b },
                        if a >= b { a } else { b },
                        if a < b { a } else { b },
                        if a <= b { a } else { b },
                        if a > b { b } else { a },
                        if a >= b { b } else { a },
                        if a < b { b } else { a },
                        if a <= b { b } else { a },
                        if b > a { a } else { b },
                        if b <= a { a } else { b },
                        if a == b { a } else { b },
                        if a != b { a } else { b },
                    ];
                    for (op, w) in want.iter().enumerate() {
                        assert_eq!(r[op][k], *w, "{} op {op}: {a} vs {b}", stringify!($name));
                        h.add(r[op][k] as u64);
                    }
                }
            }
        }
    };
}

minmax!(minmax_i8x16, i8, 16, [i8::MIN, i8::MIN + 1, -2, -1, 0, 1, 2, 0x55, i8::MAX - 1, i8::MAX]);
minmax!(minmax_u8x16, u8, 16, [0, 1, 2, 0x55, 0x7f, 0x80, 0x81, 0xaa, u8::MAX - 1, u8::MAX]);
minmax!(minmax_i16x8, i16, 8, [i16::MIN, i16::MIN + 1, -2, -1, 0, 1, 0x7f, 0x80, i16::MAX - 1, i16::MAX]);
minmax!(minmax_u16x8, u16, 8, [0, 1, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0x8001, u16::MAX - 1, u16::MAX]);
minmax!(minmax_i32x4, i32, 4, [i32::MIN, i32::MIN + 1, -2, -1, 0, 1, 0xffff, i32::MAX - 1, i32::MAX]);
minmax!(minmax_u32x4, u32, 4, [0, 1, 0xffff, 0x7fff_ffff, 0x8000_0000, 0x8000_0001, u32::MAX - 1, u32::MAX]);
minmax!(minmax_i64x2, i64, 2, [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::from(u32::MAX), i64::MAX - 1, i64::MAX]);
minmax!(minmax_u64x2, u64, 2, [0, 1, u64::from(u32::MAX), 1 << 63, (1 << 63) + 1, u64::MAX - 1, u64::MAX]);
minmax!(minmax_i8x32, i8, 32, [i8::MIN, i8::MIN + 1, -1, 0, 1, i8::MAX - 1, i8::MAX]);
minmax!(minmax_u32x8, u32, 8, [0, 1, 0x7fff_ffff, 0x8000_0000, u32::MAX - 1, u32::MAX]);
minmax!(minmax_i32x8, i32, 8, [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX]);

#[cfg(target_arch = "x86_64")]
mod x86_minmax {
    use super::H;
    use std::arch::x86_64::*;
    use std::hint::black_box;

    #[target_feature(enable = "sse4.1")]
    #[inline(never)]
    fn ops(a: __m128i, b: __m128i) -> [__m128i; 12] {
        [
            _mm_max_epi8(a, b),
            _mm_min_epi8(a, b),
            _mm_max_epu8(a, b),
            _mm_min_epu8(a, b),
            _mm_max_epi16(a, b),
            _mm_min_epi16(a, b),
            _mm_max_epu16(a, b),
            _mm_min_epu16(a, b),
            _mm_max_epi32(a, b),
            _mm_min_epi32(a, b),
            _mm_max_epu32(a, b),
            _mm_min_epu32(a, b),
        ]
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    fn ops256(a: __m256i, b: __m256i) -> [__m256i; 4] {
        [_mm256_max_epi32(a, b), _mm256_min_epu32(a, b), _mm256_max_epu8(a, b), _mm256_min_epi16(a, b)]
    }

    fn lanes(v: u128, bits: u32) -> impl Iterator<Item = u128> {
        (0..128 / bits).map(move |i| (v >> (i * bits)) & (u128::MAX >> (128 - bits)))
    }

    fn sext(x: u128, bits: u32) -> i128 {
        ((x << (128 - bits)) as i128) >> (128 - bits)
    }

    fn model(op: usize, a: u128, b: u128) -> u128 {
        let bits = [8, 8, 8, 8, 16, 16, 16, 16, 32, 32, 32, 32][op];
        let signed = op % 4 < 2;
        let max = op % 2 == 0;
        let mut r = 0u128;
        for (i, (x, y)) in lanes(a, bits).zip(lanes(b, bits)).enumerate() {
            let x_wins = if signed { (sext(x, bits) > sext(y, bits)) == max } else { (x > y) == max };
            r |= (if x_wins { x } else { y }) << (i as u32 * bits);
        }
        r
    }

    pub fn run(h: &mut H) {
        let words: [u128; 10] = [
            0,
            u128::MAX,
            0x8000_0000_8000_0000_8000_0000_8000_0000,
            0x7fff_ffff_7fff_ffff_7fff_ffff_7fff_ffff,
            0x8080_8080_8080_8080_7f7f_7f7f_7f7f_7f7f,
            0x0001_8000_7fff_ffff_0000_ffff_8001_7ffe,
            0xffff_ffff_0000_0001_8000_0000_7fff_ffff,
            0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
            0x5555_5555_5555_5555_aaaa_aaaa_aaaa_aaaa,
            1,
        ];
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        for &a in &words {
            for &b in &words {
                let r = unsafe { ops(black_box(std::mem::transmute::<u128, __m128i>(a)), black_box(std::mem::transmute::<u128, __m128i>(b))) };
                for (op, v) in r.iter().enumerate() {
                    let got: u128 = unsafe { std::mem::transmute(*v) };
                    assert_eq!(got, model(op, a, b), "_mm min/max op {op}: {a:032x} {b:032x}");
                    h.add(got as u64 ^ (got >> 64) as u64);
                }
                if avx2 {
                    let (wa, wb): (__m256i, __m256i) = unsafe { (std::mem::transmute([a, b]), std::mem::transmute([b, a])) };
                    let r = unsafe { ops256(black_box(wa), black_box(wb)) };
                    for (op, v) in r.iter().enumerate() {
                        let got: [u128; 2] = unsafe { std::mem::transmute(*v) };
                        let m = [8, 11, 2, 5][op];
                        assert_eq!(got, [model(m, a, b), model(m, b, a)], "_mm256 min/max op {op}");
                    }
                }
            }
        }
        println!("x86 min/max intrinsics: match");
    }
}

// ------------------------------------------------------------ bsl

#[cfg(target_arch = "aarch64")]
mod neon_bsl {
    use super::H;
    use std::arch::aarch64::*;
    use std::hint::black_box;
    use std::mem::transmute;

    #[inline(never)]
    fn ops(m: u128, a: u128, b: u128) -> [u128; 8] {
        unsafe {
            let (mm, aa, bb): (uint8x16_t, uint8x16_t, uint8x16_t) = (transmute(m), transmute(a), transmute(b));
            [
                transmute(vbslq_u8(mm, aa, bb)),
                transmute(vbslq_s8(mm, transmute(aa), transmute(bb))),
                transmute(vbslq_u16(transmute(mm), transmute(aa), transmute(bb))),
                transmute(vbslq_u32(transmute(mm), transmute(aa), transmute(bb))),
                transmute(vbslq_u64(transmute(mm), transmute(aa), transmute(bb))),
                transmute(vbslq_f32(transmute(mm), transmute(aa), transmute(bb))),
                transmute(vbslq_f64(transmute(mm), transmute(aa), transmute(bb))),
                transmute::<uint8x8_t, u64>(vbsl_u8(transmute(m as u64), transmute(a as u64), transmute(b as u64))) as u128,
            ]
        }
    }

    pub fn run(h: &mut H) {
        let masks: [u128; 9] = [
            0xaaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaaa_aaaa,
            0x5555_5555_5555_5555_5555_5555_5555_5555,
            0x0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f,
            0xf0f0_f0f0_f0f0_f0f0_f0f0_f0f0_f0f0_f0f0,
            0x00ff_ff00_00ff_ff00_ff00_00ff_ff00_00ff,
            0x8000_0000_0000_0001_0000_0001_8000_0000,
            0,
            u128::MAX,
            0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
        ];
        let vals: [u128; 4] = [0x0123_4567_89ab_cdef_fedc_ba98_7654_3210, !0x0123_4567_89ab_cdef_fedc_ba98_7654_3210, u128::MAX, 0x7ff8_0000_0000_0001_ffc0_0001_7f80_0001];
        for &m in &masks {
            for &a in &vals {
                for &b in &vals {
                    let r = ops(black_box(m), black_box(a), black_box(b));
                    let want = (m & a) | (!m & b);
                    for (k, &v) in r.iter().enumerate() {
                        let w = if k == 7 { want as u64 as u128 } else { want };
                        assert_eq!(v, w, "vbsl {k}: m={m:032x} a={a:032x} b={b:032x}");
                        h.add(v as u64 ^ (v >> 64) as u64);
                    }
                }
            }
        }
        println!("NEON bsl: match");
    }
}

// ------------------------------------------------------------ zero tests

/// Zero, single bits at both ends of every 8-, 16-, 32- and 64-bit lane
/// of 128 bits, all ones and alternating bits.
fn edge_words() -> Vec<u128> {
    let mut v = vec![0, u128::MAX, 0x5555_5555_5555_5555_5555_5555_5555_5555, !0x5555_5555_5555_5555_5555_5555_5555_5555];
    for k in [0, 7, 8, 15, 16, 31, 32, 63, 64, 65, 95, 96, 120, 126, 127] {
        v.push(1 << k);
        v.push(!(1u128 << k));
    }
    v
}

#[inline(never)]
fn mask_tests(a: u64x2, b: u64x2) -> [bool; 6] {
    let m = a.simd_ne(Simd::splat(0));
    let e = a.simd_eq(b);
    [m.any(), m.all(), e.any(), e.all(), (a & b).reduce_or() == 0, (a | b).reduce_or() != 0]
}

#[inline(never)]
fn byte_mask_tests(a: u8x16, b: u8x16) -> [bool; 4] {
    let e = a.simd_eq(b);
    let n = a.simd_ne(Simd::splat(0));
    [e.any(), e.all(), n.any(), n.all()]
}

fn portable_zero_tests(h: &mut H) {
    let words = edge_words();
    for &a in &words {
        for &b in &words {
            let (x, y) = (u64x2::from_array([a as u64, (a >> 64) as u64]), u64x2::from_array([b as u64, (b >> 64) as u64]));
            let r = mask_tests(black_box(x), black_box(y));
            let (al, bl) = ([a as u64, (a >> 64) as u64], [b as u64, (b >> 64) as u64]);
            let want = [
                al.iter().any(|&l| l != 0),
                al.iter().all(|&l| l != 0),
                (0..2).any(|k| al[k] == bl[k]),
                (0..2).all(|k| al[k] == bl[k]),
                a & b == 0,
                a | b != 0,
            ];
            assert_eq!(r, want, "u64x2 masks {a:032x} {b:032x}");
            let r8 = byte_mask_tests(black_box(u8x16::from_array(a.to_le_bytes())), black_box(u8x16::from_array(b.to_le_bytes())));
            let (ab, bb) = (a.to_le_bytes(), b.to_le_bytes());
            let w8 = [(0..16).any(|k| ab[k] == bb[k]), (0..16).all(|k| ab[k] == bb[k]), ab.iter().any(|&x| x != 0), ab.iter().all(|&x| x != 0)];
            assert_eq!(r8, w8, "u8x16 masks {a:032x} {b:032x}");
            for x in r.iter().chain(&r8) {
                h.add(u64::from(*x));
            }
        }
    }
    println!("mask any/all and OR reductions: match");
}

#[cfg(target_arch = "x86_64")]
mod x86_ptest {
    use super::H;
    use std::arch::x86_64::*;
    use std::hint::black_box;
    use std::mem::transmute;

    #[target_feature(enable = "sse4.1")]
    #[inline(never)]
    fn tests(a: __m128i, b: __m128i) -> [i32; 3] {
        [_mm_testz_si128(a, b), _mm_testc_si128(a, b), _mm_testnzc_si128(a, b)]
    }

    /// The zero tests as branches, both ways round.
    #[target_feature(enable = "sse4.1")]
    #[inline(never)]
    fn branches(a: __m128i, b: __m128i) -> u32 {
        let mut r = 0;
        if _mm_testz_si128(a, b) != 0 {
            r |= 1;
        }
        if _mm_testz_si128(a, b) == 0 {
            r |= 2;
        }
        if _mm_testc_si128(a, b) != 0 {
            r |= 4;
        }
        if _mm_testc_si128(a, b) == 0 {
            r |= 8;
        }
        if _mm_testz_si128(a, a) == 0 {
            r |= 16;
        }
        r
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    fn tests256(a: __m256i, b: __m256i) -> [i32; 3] {
        [_mm256_testz_si256(a, b), _mm256_testc_si256(a, b), _mm256_testnzc_si256(a, b)]
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    fn branches256(a: __m256i, b: __m256i) -> u32 {
        let mut r = 0;
        if _mm256_testz_si256(a, b) != 0 {
            r |= 1;
        }
        if _mm256_testz_si256(a, b) == 0 {
            r |= 2;
        }
        let e = _mm256_cmpeq_epi8(a, b);
        if _mm256_testz_si256(e, e) == 0 {
            r |= 4;
        }
        r
    }

    /// The first index of `n` in `h`, 32 bytes at a time (as AVX2 memchr).
    #[target_feature(enable = "avx2")]
    #[inline(never)]
    fn find(h: &[u8], n: u8) -> Option<usize> {
        let v = _mm256_set1_epi8(n as i8);
        let mut i = 0;
        while i + 32 <= h.len() {
            let x = unsafe { _mm256_loadu_si256(h.as_ptr().add(i) as *const __m256i) };
            let eq = _mm256_cmpeq_epi8(x, v);
            if _mm256_testz_si256(eq, eq) == 0 {
                return Some(i + _mm256_movemask_epi8(eq).trailing_zeros() as usize);
            }
            i += 32;
        }
        h[i..].iter().position(|&b| b == n).map(|p| p + i)
    }

    pub fn run(h: &mut H) {
        let words = super::edge_words();
        for &a in &words {
            for &b in &words {
                let (x, y): (__m128i, __m128i) = unsafe { (transmute(a), transmute(b)) };
                let (zf, cf) = (a & b == 0, !a & b == 0);
                let want = [zf as i32, cf as i32, (!zf && !cf) as i32];
                let r = unsafe { tests(black_box(x), black_box(y)) };
                assert_eq!(r, want, "ptest {a:032x} {b:032x}");
                let br = unsafe { branches(black_box(x), black_box(y)) };
                let wbr = (zf as u32) | (!zf as u32) << 1 | (cf as u32) << 2 | (!cf as u32) << 3 | ((a != 0) as u32) << 4;
                assert_eq!(br, wbr, "ptest branches {a:032x} {b:032x}");
                h.add(br as u64);
                for x in r {
                    h.add(x as u64);
                }
            }
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // The 128-bit words in either half; single bits at 127/128/255.
            let mut wide: Vec<[u128; 2]> = Vec::new();
            for &w in &words {
                wide.push([w, 0]);
                wide.push([0, w]);
                wide.push([w, w]);
            }
            for &a in &wide {
                for &b in &wide {
                    let (x, y): (__m256i, __m256i) = unsafe { (transmute(a), transmute(b)) };
                    let zf = a[0] & b[0] == 0 && a[1] & b[1] == 0;
                    let cf = !a[0] & b[0] == 0 && !a[1] & b[1] == 0;
                    let r = unsafe { tests256(black_box(x), black_box(y)) };
                    assert_eq!(r, [zf as i32, cf as i32, (!zf && !cf) as i32], "vptest {a:032x?} {b:032x?}");
                    let br = unsafe { branches256(black_box(x), black_box(y)) };
                    let eq = (0..32).any(|k| unsafe { transmute::<[u128; 2], [u8; 32]>(a)[k] == transmute::<[u128; 2], [u8; 32]>(b)[k] });
                    assert_eq!(br, (zf as u32) | (!zf as u32) << 1 | (eq as u32) << 2, "vptest branches {a:032x?} {b:032x?}");
                    h.add(br as u64);
                }
            }
            let mut hay: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8 | 1).collect();
            for at in [0, 1, 31, 32, 33, 63, 64, 255, 256, 1000, 4063, 4064, 4090, 4095] {
                hay[at] = 0;
                assert_eq!(unsafe { find(black_box(&hay), 0) }, Some(at), "find at {at}");
                hay[at] = 1;
            }
            assert_eq!(unsafe { find(black_box(&hay), 0) }, None);
            println!("x86 ptest / vptest: match");
        } else {
            println!("x86 ptest: match");
        }
    }
}

fn main() {
    let mut h = H(0xcbf2_9ce4_8422_2325);
    byte_products(&mut h);
    minmax_i8x16(&mut h);
    minmax_u8x16(&mut h);
    minmax_i16x8(&mut h);
    minmax_u16x8(&mut h);
    minmax_i32x4(&mut h);
    minmax_u32x4(&mut h);
    minmax_i64x2(&mut h);
    minmax_u64x2(&mut h);
    minmax_i8x32(&mut h);
    minmax_u32x8(&mut h);
    minmax_i32x8(&mut h);
    println!("portable min/max selects: match");
    #[cfg(target_arch = "x86_64")]
    x86_minmax::run(&mut h);
    #[cfg(target_arch = "aarch64")]
    neon_bsl::run(&mut h);
    portable_zero_tests(&mut h);
    #[cfg(target_arch = "x86_64")]
    x86_ptest::run(&mut h);
    println!("hash {:016x}", h.0);
}
