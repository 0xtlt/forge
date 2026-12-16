// AVX-NE-CONVERT (`_mm*_bcstne{bf16,sh}_ps`, `_mm*_cvtne{e,o}{bf16,ph}_ps`,
// `_mm*_cvtneps_avx_pbh`) against a scalar model of the SDM pseudo-code.
// Forge emulates the instructions, so `--emulated` runs them whatever the
// CPU; otherwise they only run when the CPU has AVX-NE-CONVERT.
#![feature(stdarch_x86_avx512_bf16, stdarch_x86_avx512_f16)]
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};

    // Integer-only, so the model does not depend on the backend's own f16
    // conversion; NaNs are quieted as `vcvtph2ps` does.
    fn f16_to_f32(h: u16) -> u32 {
        let (sign, exp, m) = (
            ((h & 0x8000) as u32) << 16,
            ((h >> 10) & 0x1f) as u32,
            (h & 0x3ff) as u32,
        );
        sign | match (exp, m) {
            (0, 0) => 0,
            (0, _) => {
                let p = 31 - m.leading_zeros();
                ((p + 103) << 23) | ((m << (23 - p)) & 0x7f_ffff)
            }
            (31, 0) => 0x7f80_0000,
            (31, _) => 0x7fc0_0000 | (m << 13),
            _ => ((exp + 112) << 23) | (m << 13),
        }
    }

    fn f32_to_bf16(x: u32) -> u16 {
        let mag = x & 0x7fff_ffff;
        if mag < 0x0080_0000 {
            (x >> 16) as u16 & 0x8000
        } else if mag == 0x7f80_0000 {
            (x >> 16) as u16
        } else if mag > 0x7f80_0000 {
            (x >> 16) as u16 | 0x40
        } else {
            (x.wrapping_add(0x7fff + ((x >> 16) & 1)) >> 16) as u16
        }
    }

    fn words(seed: u64, n: usize) -> Vec<u16> {
        let mut s = seed;
        let special = [
            0, 0x8000, 0x0001, 0x83ff, 0x0400, 0x7c00, 0xfc00, 0x7c01, 0x7e00, 0x7bff, 0x3c00,
        ];
        (0..n)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                if s % 4 == 0 {
                    special[i % special.len()]
                } else {
                    s as u16
                }
            })
            .collect()
    }

    fn floats(seed: u64, n: usize) -> Vec<u32> {
        let mut s = seed;
        #[rustfmt::skip]
        let special = [
            0, 0x8000_0000, 0x0000_0001, 0x807f_ffff, 0x0080_0000, 0x7f80_0000, 0xff80_0000,
            0x7f80_0001, 0x7fc0_0000, 0x7f7f_ffff, 0x3f80_8000, 0x3f81_8000, 0x3f80_8001, 0x3f80_7fff,
        ];
        (0..n)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                if s % 3 == 0 {
                    special[i % special.len()]
                } else {
                    s as u32
                }
            })
            .collect()
    }

    #[target_feature(enable = "avxneconvert")]
    unsafe fn widen(w: &[u16; 16]) -> [[u32; 8]; 12] {
        let p = w.as_ptr();
        let t128 = |v: __m128| -> [u32; 8] {
            let a: [u32; 4] = transmute(v);
            [a[0], a[1], a[2], a[3], 0, 0, 0, 0]
        };
        let t256 = |v: __m256| -> [u32; 8] { transmute(v) };
        [
            t128(_mm_bcstnebf16_ps(p.add(3).cast())),
            t256(_mm256_bcstnebf16_ps(p.add(5).cast())),
            t128(_mm_bcstnesh_ps(p.add(3).cast())),
            t256(_mm256_bcstnesh_ps(p.add(5).cast())),
            t128(_mm_cvtneebf16_ps(p.cast())),
            t256(_mm256_cvtneebf16_ps(p.cast())),
            t128(_mm_cvtneeph_ps(p.cast())),
            t256(_mm256_cvtneeph_ps(p.cast())),
            t128(_mm_cvtneobf16_ps(p.cast())),
            t256(_mm256_cvtneobf16_ps(p.cast())),
            t128(_mm_cvtneoph_ps(p.cast())),
            t256(_mm256_cvtneoph_ps(p.cast())),
        ]
    }

    #[target_feature(enable = "avxneconvert")]
    unsafe fn narrow(f: &[u32; 8]) -> [[u16; 8]; 2] {
        let a = _mm_loadu_ps(f.as_ptr().cast());
        let b = _mm256_loadu_ps(f.as_ptr().cast());
        [
            transmute(_mm_cvtneps_avx_pbh(a)),
            transmute(_mm256_cvtneps_avx_pbh(b)),
        ]
    }

    pub fn run() {
        let emulated = std::env::args().any(|a| a == "--emulated");
        if !emulated && !is_x86_feature_detected!("avxneconvert") {
            println!("avxneconvert: skipped");
            return;
        }
        let bf = |h: u16| (h as u32) << 16;
        let mut checked = 0;
        for seed in 1..60u64 {
            let w: [u16; 16] = black_box(words(seed, 16).try_into().unwrap());
            let r = unsafe { widen(&w) };
            for (k, (got, lanes)) in r.iter().zip([4, 8].iter().cycle()).enumerate() {
                for i in 0..8 {
                    // Forms come in (128, 256) pairs, bf16 then f16, for
                    // broadcast, even and odd.
                    let src = match k / 4 {
                        0 => w[if k % 2 == 0 { 3 } else { 5 }],
                        1 => w[2 * i],
                        _ => w[2 * i + 1],
                    };
                    let half = (k / 2) % 2 == 1;
                    let want = if i >= *lanes {
                        0
                    } else if half {
                        f16_to_f32(src)
                    } else {
                        bf(src)
                    };
                    assert_eq!(
                        got[i], want,
                        "widen form {k} seed {seed} lane {i} src {src:#06x}"
                    );
                    checked += 1;
                }
            }
            let f: [u32; 8] = black_box(floats(seed, 8).try_into().unwrap());
            let [n128, n256] = unsafe { narrow(&f) };
            for i in 0..8 {
                let want = if i < 4 { f32_to_bf16(f[i]) } else { 0 };
                assert_eq!(
                    n128[i], want,
                    "cvtneps_avx_pbh seed {seed} lane {i} src {:#010x}",
                    f[i]
                );
                assert_eq!(
                    n256[i],
                    f32_to_bf16(f[i]),
                    "256 cvtneps_avx_pbh seed {seed} lane {i} src {:#010x}",
                    f[i]
                );
                checked += 2;
            }
        }
        println!("avxneconvert: {checked} lanes ok");
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
