#![feature(core_intrinsics, repr_simd)]
#![allow(internal_features, non_camel_case_types)]
// 512-bit fused multiply-adds: `_mm512_fmadd_ps/pd` and their `fmsub`,
// `fnmadd`, `fnmsub` and masked forms, plus `simd_fma` and
// `simd_relaxed_fma` on `f32x16`/`f64x8` directly, on NaN (quiet and
// signaling, both signs, with payloads), infinities, signed zeros,
// subnormals and products whose single rounding differs from a multiply
// then add. Every lane is checked against `mul_add`; each operation prints
// a hash of its result bits, so LLVM and Forge outputs compare bit for bit.
// A lane with NaN in more than one input hashes as "NaN": which input's
// payload wins depends on the operand order the backend picks, as it
// does in LLVM.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::hint::black_box;
    use std::intrinsics::simd::{simd_fma, simd_relaxed_fma};
    use std::mem::transmute;

    #[repr(simd)]
    #[derive(Copy, Clone)]
    pub struct f32x16([f32; 16]);
    #[repr(simd)]
    #[derive(Copy, Clone)]
    pub struct f64x8([f64; 8]);

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    struct Hash(u64);
    impl Hash {
        fn word(&mut self, w: u64) {
            for b in w.to_le_bytes() {
                self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
            }
        }
    }

    const F32: [u32; 20] = [
        0, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0xffc0_0000,
        0x7fc1_2345, 0xff81_2345, 0x7f80_0001, 0x0000_0001, 0x8000_0001, 0x007f_ffff, 0x7f7f_ffff, 0xff7f_ffff,
        // 1 + 2^-23 and -(1 + 2^-22): (1 + 2^-23)^2 - (1 + 2^-22) = 2^-46
        // fused, 0 when the product rounds first.
        0x3f80_0001, 0xbf80_0002, 0x4000_0000, 0x3eaa_aaab,
    ];
    const F64: [u64; 18] = [
        0,
        0x8000_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0xbff0_0000_0000_0000,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_0000,
        0xfff8_0000_0000_0000,
        0x7ff8_0000_0012_3456,
        0xfff0_0000_0012_3456,
        0x7ff0_0000_0000_0001,
        0x0000_0000_0000_0001,
        0x8000_0000_0000_0001,
        0x7fef_ffff_ffff_ffff,
        0x3ff0_0000_0000_0001,
        0xbff0_0000_0000_0002,
        0x4000_0000_0000_0000,
        0x3fd5_5555_5555_5555,
    ];

    /// Triples of lane bits: every special value against every other in
    /// all three positions, then random bits.
    fn triples(specials: &[u64], random: impl Fn(&mut Rng) -> u64) -> Vec<[u64; 3]> {
        let mut out = Vec::new();
        for &a in specials {
            for &b in specials {
                for &c in specials {
                    out.push([a, b, c]);
                }
            }
        }
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..8192 {
            out.push([random(&mut r), random(&mut r), random(&mut r)]);
        }
        out
    }

    macro_rules! suite {
        ($mod:ident, $f:ty, $bits:ty, $lanes:expr, $v:ty, $m:ty, $mask:ty, $specials:expr, $random:expr,
         $load:ident, $fmadd:ident, $fmsub:ident, $fnmadd:ident, $fnmsub:ident, $mask_fmadd:ident, $mask3_fmadd:ident, $maskz_fmadd:ident) => {
            pub mod $mod {
                use super::*;

                /// The operations, each `(a, b, c) -> r` on whole vectors.
                #[target_feature(enable = "avx512f")]
                fn op(k: usize, a: $m, b: $m, c: $m) -> $m {
                    let (va, vb, vc): ($v, $v, $v) = unsafe { (transmute(a), transmute(b), transmute(c)) };
                    match k {
                        0 => $fmadd(a, b, c),
                        1 => $fmsub(a, b, c),
                        2 => $fnmadd(a, b, c),
                        3 => $fnmsub(a, b, c),
                        4 => $mask_fmadd(a, (0b1010_0110_1100_0101u32 as $mask), b, c),
                        5 => $mask3_fmadd(a, b, c, (0b0101_1001_0011_1010u32 as $mask)),
                        6 => $maskz_fmadd((0b1100_0011_0101_1010u32 as $mask), a, b, c),
                        7 => unsafe { transmute(simd_fma(va, vb, vc)) },
                        _ => unsafe { transmute(simd_relaxed_fma(va, vb, vc)) },
                    }
                }
                const NAMES: [&str; 9] = ["fmadd", "fmsub", "fnmadd", "fnmsub", "mask_fmadd", "mask3_fmadd", "maskz_fmadd", "simd_fma", "simd_relaxed_fma"];

                /// Lane `i` of operation `k` on lanes `x`, `y`, `z`.
                fn model(k: usize, i: usize, x: $f, y: $f, z: $f) -> $f {
                    let fma = |a: $f, b: $f, c: $f| a.mul_add(b, c);
                    let on = |m: u32| (m >> i) & 1 == 1;
                    match k {
                        1 => fma(x, y, -z),
                        2 => fma(-x, y, z),
                        3 => fma(-x, y, -z),
                        4 => if on(0b1010_0110_1100_0101) { fma(x, y, z) } else { x },
                        5 => if on(0b0101_1001_0011_1010) { fma(x, y, z) } else { z },
                        6 => if on(0b1100_0011_0101_1010) { fma(x, y, z) } else { 0.0 },
                        _ => fma(x, y, z),
                    }
                }

                pub fn run(tag: &str) {
                    let data = triples(&$specials, $random);
                    for k in 0..NAMES.len() {
                        let mut h = Hash(0xcbf2_9ce4_8422_2325);
                        for chunk in data.chunks($lanes) {
                            let lane = |j: usize, i: usize| chunk[i % chunk.len()][j] as $bits;
                            let a: [$bits; $lanes] = std::array::from_fn(|i| lane(0, i));
                            let b: [$bits; $lanes] = std::array::from_fn(|i| lane(1, i));
                            let c: [$bits; $lanes] = std::array::from_fn(|i| lane(2, i));
                            let r: [$bits; $lanes] = unsafe {
                                let (a, b, c) = ($load(a.as_ptr().cast()), $load(b.as_ptr().cast()), $load(c.as_ptr().cast()));
                                transmute(black_box(op as unsafe fn(usize, $m, $m, $m) -> $m)(black_box(k), black_box(a), black_box(b), black_box(c)))
                            };
                            for i in 0..$lanes {
                                let (x, y, z) = (<$f>::from_bits(a[i]), <$f>::from_bits(b[i]), <$f>::from_bits(c[i]));
                                let got = <$f>::from_bits(r[i]);
                                let want = model(k, i, x, y, z);
                                let nans = [x, y, z].iter().filter(|v| v.is_nan()).count();
                                if want.is_nan() {
                                    assert!(got.is_nan(), "{tag} {} lane {i}: {x:e} {y:e} {z:e} -> {got:e}", NAMES[k]);
                                } else {
                                    assert_eq!(got.to_bits(), want.to_bits(), "{tag} {} lane {i}: {x:e} {y:e} {z:e}", NAMES[k]);
                                }
                                // A NaN result keeps its payload, but its sign is
                                // unspecified: LLVM -O0 negates with a sign-mask XOR
                                // before `vfmadd` (flipping a NaN input's sign) while
                                // -O1 and up fold it into `vfmsub`/`vfnmadd` (which do
                                // not). Which input NaN wins with several is unspecified
                                // too.
                                h.word(match (got.is_nan(), nans > 1) {
                                    (true, true) => u64::MAX,
                                    (true, false) => u64::from(r[i] & (<$bits>::MAX >> 1)),
                                    _ => u64::from(r[i]),
                                });
                            }
                        }
                        println!("{tag} {} {:016x}", NAMES[k], h.0);
                    }
                }
            }
        };
    }

    suite!(ps, f32, u32, 16, f32x16, __m512, u16, F32.map(u64::from), |r: &mut Rng| r.next() as u32 as u64,
        _mm512_loadu_ps, _mm512_fmadd_ps, _mm512_fmsub_ps, _mm512_fnmadd_ps, _mm512_fnmsub_ps,
        _mm512_mask_fmadd_ps, _mm512_mask3_fmadd_ps, _mm512_maskz_fmadd_ps);
    suite!(pd, f64, u64, 8, f64x8, __m512d, u8, F64, |r: &mut Rng| r.next(),
        _mm512_loadu_pd, _mm512_fmadd_pd, _mm512_fmsub_pd, _mm512_fnmadd_pd, _mm512_fnmsub_pd,
        _mm512_mask_fmadd_pd, _mm512_mask3_fmadd_pd, _mm512_maskz_fmadd_pd);

    /// The accumulation loop of a dot product: the accumulator stays in a
    /// `zmm` register across iterations.
    #[target_feature(enable = "avx512f")]
    fn dot(a: &[f32], b: &[f32]) -> [f32; 16] {
        let mut acc = _mm512_setzero_ps();
        for (x, y) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
            acc = unsafe { _mm512_fmadd_ps(_mm512_loadu_ps(x.as_ptr()), _mm512_loadu_ps(y.as_ptr()), acc) };
        }
        unsafe { transmute(acc) }
    }

    pub fn run() {
        if !is_x86_feature_detected!("avx512f") {
            println!("avx512f not detected");
            return;
        }
        ps::run("ps");
        pd::run("pd");
        let mut r = Rng(5);
        let a: Vec<f32> = (0..4096).map(|_| (r.next() >> 40) as f32 / 1024.0 - 8192.0).collect();
        let b: Vec<f32> = (0..4096).map(|_| (r.next() >> 40) as f32 / 4096.0).collect();
        let mut want = [0f32; 16];
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            want[i % 16] = x.mul_add(*y, want[i % 16]);
        }
        let got = unsafe { dot(black_box(&a), black_box(&b)) };
        assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits));
        println!("dot {:08x?}", got.map(f32::to_bits));
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
