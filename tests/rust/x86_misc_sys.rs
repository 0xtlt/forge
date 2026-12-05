#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};

    fn fnv(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for &b in bytes {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
        h
    }

    // Plain-Rust model of MASKMOVDQU: byte i of `a` lands in buf[i] iff the
    // top bit of mask[i] is set.
    fn maskmov_model(a: [u8; 16], mask: [u8; 16], buf: &mut [u8; 16]) {
        for i in 0..16 {
            if mask[i] & 0x80 != 0 {
                buf[i] = a[i];
            }
        }
    }

    #[allow(deprecated)]
    fn csr() {
        unsafe {
            let default = _mm_getcsr();
            let ok_default = default == 0x1F80;
            let saved = default;
            _mm_setcsr(saved | 0x8000);
            let with_ftz = _mm_getcsr();
            _mm_setcsr(saved);
            let restored = _mm_getcsr();
            let ok = ok_default && with_ftz == (saved | 0x8000) && restored == saved;
            println!("mxcsr: {} {:016x}", ok, fnv(&[default as u8, (default >> 8) as u8, with_ftz as u8, (with_ftz >> 8) as u8]));
            assert!(ok_default, "default mxcsr {default:#x}");
            assert_eq!(with_ftz, saved | 0x8000);
            assert_eq!(restored, saved);
        }
    }

    fn tsc() {
        unsafe {
            let a = black_box(_rdtsc());
            let b = black_box(_rdtsc());
            let c = black_box(_rdtsc());
            let mut aux1 = 0u32;
            let mut aux2 = 0u32;
            let p = black_box(__rdtscp(&mut aux1));
            let q = black_box(__rdtscp(&mut aux2));
            let mono = a != 0 && a <= b && b <= c && c <= p && p <= q;
            println!("rdtsc: {} {:016x}", mono, fnv(&[(a != 0) as u8, (a <= b) as u8, (b <= c) as u8, (c <= p) as u8, (p <= q) as u8]));
            assert!(a != 0);
            assert!(a <= b && b <= c, "rdtsc went backwards: {a} {b} {c}");
            assert!(c <= p && p <= q, "rdtscp went backwards: {c} {p} {q}");
        }
    }

    fn fences() {
        unsafe {
            let data = black_box([7u8; 64]);
            _mm_sfence();
            _mm_lfence();
            _mm_mfence();
            _mm_pause();
            _mm_clflush(data.as_ptr());
            _mm_clflush(data.as_ptr().add(63));
            let sum: u32 = black_box(data).iter().map(|&b| b as u32).sum();
            println!("fence: {} {:016x}", sum == 7 * 64, fnv(&sum.to_le_bytes()));
            assert_eq!(sum, 7 * 64);
        }
    }

    fn maskmov() {
        if !is_x86_feature_detected!("sse2") {
            println!("maskmov: false 0000000000000000");
            return;
        }
        let a: [u8; 16] = core::array::from_fn(|i| 0x10 + i as u8);
        let masks: [[u8; 16]; 6] = [
            [0; 16],
            [0xFF; 16],
            core::array::from_fn(|i| if i % 2 == 0 { 0x80 } else { 0x00 }),
            core::array::from_fn(|i| if i < 8 { 0x80 } else { 0x7F }),
            core::array::from_fn(|i| 1u8 << (i % 8)),
            core::array::from_fn(|i| if i == 0 || i == 15 || i == 7 { 0xC1 } else { 0x7E }),
        ];
        let mut h = 0u64;
        let mut all = true;
        for mask in masks {
            let mut got = [0xA5u8; 16];
            let mut want = [0xA5u8; 16];
            maskmov_model(a, mask, &mut want);
            unsafe {
                let va: __m128i = transmute(black_box(a));
                let vm: __m128i = transmute(black_box(mask));
                _mm_maskmoveu_si128(va, vm, got.as_mut_ptr() as *mut i8);
            }
            let got = black_box(got);
            all &= got == want;
            h ^= fnv(&got).rotate_left(5);
            assert_eq!(got, want, "mask {mask:02x?}");
        }
        println!("maskmov: {} {:016x}", all, h);
    }

    pub fn run() {
        tsc();
        csr();
        fences();
        maskmov();
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
