// SSE4a (`_mm_extract_si64`, `_mm_extracti_si64`, `_mm_insert_si64`,
// `_mm_inserti_si64`): the known answers from the intrinsics' documentation
// examples, and a scalar model of the AMD semantics on random inputs over
// every defined (length, index) pair. Only the low qword is compared, since
// the upper one is undefined. Forge emulates the instructions, so
// `--emulated` runs them whatever the CPU; otherwise they only run when the
// CPU has SSE4a.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};

    // A length of 0 means 64.
    fn mask(len: u32) -> u64 {
        if len == 0 {
            u64::MAX
        } else {
            (1u64 << len) - 1
        }
    }

    fn extract_model(x: u64, len: u32, idx: u32) -> u64 {
        (x >> idx) & mask(len)
    }

    fn insert_model(x: u64, y: u64, len: u32, idx: u32) -> u64 {
        let m = mask(len) << idx;
        (x & !m) | ((y << idx) & m)
    }

    fn ctl(len: u32, idx: u32) -> u64 {
        (len as u64) | (idx as u64) << 8
    }

    fn low(v: __m128i) -> u64 {
        unsafe { transmute::<__m128i, [u64; 2]>(v)[0] }
    }

    fn q(lo: u64, hi: u64) -> __m128i {
        unsafe { transmute([lo, hi]) }
    }

    #[target_feature(enable = "sse4a")]
    unsafe fn extract(x: u64, len: u32, idx: u32) -> u64 {
        low(_mm_extract_si64(q(x, 0), q(ctl(len, idx), 0)))
    }

    #[target_feature(enable = "sse4a")]
    unsafe fn insert(x: u64, y: u64, len: u32, idx: u32) -> u64 {
        low(_mm_insert_si64(q(x, 0), q(y, ctl(len, idx))))
    }

    // The immediate forms over a spread of (length, index) pairs, including
    // the 64-bit (0, 0) case and fields that end at bit 63.
    macro_rules! immediates {
        ($($len:literal $idx:literal),*) => {
            #[target_feature(enable = "sse4a")]
            unsafe fn immediate_cases(x: u64, y: u64) -> Vec<(u32, u32, u64, u64)> {
                vec![$((
                    $len,
                    $idx,
                    low(_mm_extracti_si64::<$len, $idx>(q(x, 0))),
                    low(_mm_inserti_si64::<$len, $idx>(q(x, 0), q(y, 0))),
                )),*]
            }
        };
    }
    immediates!(0 0, 1 0, 1 63, 5 5, 8 8, 16 48, 31 1, 32 32, 63 0, 63 1, 13 37, 7 57);

    pub fn run() {
        let emulated = std::env::args().any(|a| a == "--emulated");
        if !emulated && !is_x86_feature_detected!("sse4a") {
            println!("sse4a: skipped");
            return;
        }
        unsafe {
            // The examples from the intrinsics' documentation.
            assert_eq!(extract(black_box(0b0110_0000_0000), 4, 8), 0b0110);
            assert_eq!(
                insert(black_box(0b1010_1010_1010), 0b0110, 4, 8),
                0b0110_1010_1010
            );
            let cases =
                immediate_cases(black_box(0x0123456789abcdef), black_box(0x0011223344556677));
            let (_, _, e, i) = cases
                .iter()
                .find(|c| (c.0, c.1) == (8, 8))
                .copied()
                .unwrap();
            assert_eq!((e, i), (0xcd, 0x0123456789ab77ef));
        }
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut checked = 0;
        for _ in 0..16 {
            let (x, y) = (black_box(next()), black_box(next()));
            // Every defined pair: (0, 0) or len != 0 with len + idx <= 64.
            for len in 0..64 {
                for idx in 0..64 {
                    if !((len == 0 && idx == 0) || (len != 0 && len + idx <= 64)) {
                        continue;
                    }
                    let (l, i) = black_box((len, idx));
                    assert_eq!(
                        unsafe { extract(x, l, i) },
                        extract_model(x, len, idx),
                        "extrq {x:#x} len {len} idx {idx}"
                    );
                    assert_eq!(
                        unsafe { insert(x, y, l, i) },
                        insert_model(x, y, len, idx),
                        "insertq {x:#x} {y:#x} len {len} idx {idx}"
                    );
                    checked += 2;
                }
            }
            for (len, idx, e, i) in unsafe { immediate_cases(x, y) } {
                assert_eq!(
                    e,
                    extract_model(x, len, idx),
                    "extrqi {x:#x} len {len} idx {idx}"
                );
                assert_eq!(
                    i,
                    insert_model(x, y, len, idx),
                    "insertqi {x:#x} {y:#x} len {len} idx {idx}"
                );
                checked += 2;
            }
        }
        println!("sse4a: {checked} cases ok");
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
