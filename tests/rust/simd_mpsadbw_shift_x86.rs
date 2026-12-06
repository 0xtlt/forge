#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};

    fn mpsad(a: &[u8], b: &[u8], imm: usize) -> [u16; 8] {
        let (base, blk) = (((imm >> 2) & 1) * 4, (imm & 3) * 4);
        std::array::from_fn(|j| (0..4).map(|k| (a[base + j + k] as i32 - b[blk + k] as i32).unsigned_abs() as u16).sum())
    }

    #[target_feature(enable = "sse4.1")]
    unsafe fn mpsad128<const IMM: i32>(a: [u8; 16], b: [u8; 16]) -> [u16; 8] {
        transmute(_mm_mpsadbw_epu8::<IMM>(transmute(a), transmute(b)))
    }

    #[target_feature(enable = "sse4.1")]
    unsafe fn mpsad128_all(a: [u8; 16], b: [u8; 16]) -> [[u16; 8]; 8] {
        [mpsad128::<0>(a, b), mpsad128::<1>(a, b), mpsad128::<2>(a, b), mpsad128::<3>(a, b),
         mpsad128::<4>(a, b), mpsad128::<5>(a, b), mpsad128::<6>(a, b), mpsad128::<7>(a, b)]
    }

    #[target_feature(enable = "avx2")]
    unsafe fn mpsad256<const IMM: i32>(a: [u8; 32], b: [u8; 32]) -> [u16; 16] {
        transmute(_mm256_mpsadbw_epu8::<IMM>(transmute(a), transmute(b)))
    }

    const IMMS256: [i32; 12] = [0, 1, 7, 8, 0b101_010, 0b111_111, 0b011_100, 0b100_001, 0b010_101, 0b110_011, 0b001_110, 0b100_100];

    #[target_feature(enable = "avx2")]
    unsafe fn mpsad256_all(a: [u8; 32], b: [u8; 32]) -> [[u16; 16]; 12] {
        [mpsad256::<0>(a, b), mpsad256::<1>(a, b), mpsad256::<7>(a, b), mpsad256::<8>(a, b),
         mpsad256::<0b101_010>(a, b), mpsad256::<0b111_111>(a, b), mpsad256::<0b011_100>(a, b),
         mpsad256::<0b100_001>(a, b), mpsad256::<0b010_101>(a, b), mpsad256::<0b110_011>(a, b),
         mpsad256::<0b001_110>(a, b), mpsad256::<0b100_100>(a, b)]
    }

    #[target_feature(enable = "avx2")]
    unsafe fn shifts256(a: [u64; 4], count: [u64; 2]) -> [[u8; 32]; 8] {
        let (a, count): (__m256i, __m128i) = (transmute(a), transmute(count));
        [_mm256_sll_epi16(a, count), _mm256_sll_epi32(a, count), _mm256_sll_epi64(a, count),
         _mm256_srl_epi16(a, count), _mm256_srl_epi32(a, count), _mm256_srl_epi64(a, count),
         _mm256_sra_epi16(a, count), _mm256_sra_epi32(a, count)].map(|v| transmute(v))
    }

    pub fn run() {
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut hash = 0u64;
        let mut mix = |bytes: &[u8]| for &b in bytes { hash = hash.rotate_left(7) ^ b as u64 };

        let has41 = is_x86_feature_detected!("sse4.1");
        let has2 = is_x86_feature_detected!("avx2");

        for round in 0..256 {
            let mut a = [0u8; 32];
            let mut b = [0u8; 32];
            for i in 0..32 {
                (a[i], b[i]) = match round {
                    0 => (255, 0),
                    1 => (0, 255),
                    2 => (255, 255),
                    3 => (i as u8, 31 - i as u8),
                    _ => (next() as u8, next() as u8),
                };
            }
            if has41 {
                let (a, b): ([u8; 16], [u8; 16]) = (a[..16].try_into().unwrap(), b[..16].try_into().unwrap());
                let got = unsafe { mpsad128_all(black_box(a), black_box(b)) };
                for imm in 0..8 {
                    assert_eq!(got[imm], mpsad(&a, &b, imm), "mpsadbw128 imm={imm} a={a:?} b={b:?}");
                    for w in got[imm] { mix(&w.to_le_bytes()); }
                }
            }
            if has2 {
                let got = unsafe { mpsad256_all(black_box(a), black_box(b)) };
                for (n, imm) in IMMS256.into_iter().enumerate() {
                    let (lo, hi) = (imm as usize & 7, (imm as usize >> 3) & 7);
                    let mut expected = [0u16; 16];
                    expected[..8].copy_from_slice(&mpsad(&a[..16], &b[..16], lo));
                    expected[8..].copy_from_slice(&mpsad(&a[16..], &b[16..], hi));
                    assert_eq!(got[n], expected, "mpsadbw256 imm={imm:#b} a={a:?} b={b:?}");
                    for w in got[n] { mix(&w.to_le_bytes()); }
                }
            }
        }

        let counts = [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, u32::MAX as u64, 1 << 32,
            (1 << 32) | 3, 1 << 63, u64::MAX];
        for _ in 0..64 {
            for count in counts {
                let a: [u64; 4] = black_box(std::array::from_fn(|_| next()));
                if has2 {
                    // Upper count bits are deliberately nonzero: only the low u64 counts.
                    let got = unsafe { shifts256(a, black_box([count, 0xfedcba9876543210])) };
                    macro_rules! check {
                        ($op:expr, $ty:ty, $n:expr, $calc:expr) => {{
                            let lanes: [$ty; $n] = unsafe { transmute(a) };
                            let expected: [u8; 32] = unsafe { transmute(lanes.map($calc)) };
                            assert_eq!(got[$op], expected, "avx2 shift op={} count={count}", $op);
                        }};
                    }
                    check!(0, u16, 16, |x: u16| if count >= 16 { 0 } else { x << count });
                    check!(1, u32, 8, |x: u32| if count >= 32 { 0 } else { x << count });
                    check!(2, u64, 4, |x: u64| if count >= 64 { 0 } else { x << count });
                    check!(3, u16, 16, |x: u16| if count >= 16 { 0 } else { x >> count });
                    check!(4, u32, 8, |x: u32| if count >= 32 { 0 } else { x >> count });
                    check!(5, u64, 4, |x: u64| if count >= 64 { 0 } else { x >> count });
                    check!(6, i16, 16, |x: i16| x >> count.min(15));
                    check!(7, i32, 8, |x: i32| x >> count.min(31));
                    for v in got { mix(&v); }
                }
            }
        }
        println!("mpsadbw/shifts: sse4.1={has41} avx2={has2} {hash:016x}");
    }
}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
