// Differential execution test for x86-64 Phase 1A native encodings & lowering:
// BMI1/BMI2 (bextr, bzhi, pdep, pext), SSSE3/SSE4.1 two-operand ops
// (psignb/w/d, pmaddubsw, pmulhrsw, packusdw), SSE4.1 immediate & unary ops
// (roundps/pd/ss/sd across immediates 0..15 including MXCSR override, insertps,
// dpps, dppd, mpsadbw, phminposuw), and SSE3/AVX unaligned loads (lddqu).

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::hint::black_box;
    use std::mem::transmute;

    struct Hasher(u64);
    impl Hasher {
        fn new() -> Self {
            Self(0x9e37_79b9_7f4a_7c15)
        }
        fn u64(&mut self, v: u64) {
            self.0 = self.0.rotate_left(7) ^ v.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        }
        fn bytes(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.0 = self.0.rotate_left(5) ^ u64::from(b);
            }
        }
        fn m128i(&mut self, v: __m128i) {
            let b: [u8; 16] = unsafe { transmute(v) };
            self.bytes(&b);
        }
        fn m128(&mut self, v: __m128) {
            let b: [u8; 16] = unsafe { transmute(v) };
            self.bytes(&b);
        }
        fn m128d(&mut self, v: __m128d) {
            let b: [u8; 16] = unsafe { transmute(v) };
            self.bytes(&b);
        }
        fn m256i(&mut self, v: __m256i) {
            let b: [u8; 32] = unsafe { transmute(v) };
            self.bytes(&b);
        }
        fn m256(&mut self, v: __m256) {
            let b: [u8; 32] = unsafe { transmute(v) };
            self.bytes(&b);
        }
        fn m256d(&mut self, v: __m256d) {
            let b: [u8; 32] = unsafe { transmute(v) };
            self.bytes(&b);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "bmi1")]
    unsafe fn test_bmi1(h: &mut Hasher) {
        let xs = [
            0u64,
            1,
            u64::MAX,
            0x0123_4567_89ab_cdef,
            0xfedc_ba98_7654_3210,
            0x8000_0000_0000_0001,
            0x5555_aaaa_3333_cccc,
        ];
        let ctls = [
            0u64,
            0x0000_0100,
            0x0000_0408,
            0x0000_0810,
            0x0000_2000,
            0x0000_201f,
            0x0000_4000,
            0x0000_403f,
            0x0000_ff00,
            0x0000_0820,
            0x0000_0840,
            0x0000_10ff,
            0xdead_beef_0000_1003,
        ];
        for &x in &xs {
            for &c in &ctls {
                let x = black_box(x);
                let c = black_box(c);
                let s = (c & 0xff) as u32;
                let l = ((c >> 8) & 0xff) as u32;
                h.u64(u64::from(_bextr2_u32(x as u32, c as u32)));
                h.u64(_bextr2_u64(x, c));
                h.u64(u64::from(_bextr_u32(x as u32, s, l)));
                h.u64(_bextr_u64(x, s, l));
                // Aliased operands (src == ctl)
                h.u64(u64::from(_bextr2_u32(x as u32, x as u32)));
                h.u64(_bextr2_u64(x, x));
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "bmi2")]
    unsafe fn test_bmi2(h: &mut Hasher) {
        let xs = [
            0u64,
            1,
            u64::MAX,
            0x0123_4567_89ab_cdef,
            0xfedc_ba98_7654_3210,
            0x8000_0000_0000_0001,
            0x5555_5555_aaaa_aaaa,
        ];
        let ms = [
            0u64,
            1,
            31,
            32,
            33,
            63,
            64,
            65,
            255,
            256,
            0x0f0f_0f0f_0f0f_0f0f,
            0x5555_5555_5555_5555,
            0xaaaa_aaaa_aaaa_aaaa,
            0x8000_0000_0000_0001,
            0xffff_ffff_0000_0000,
            u64::MAX,
        ];
        for &x in &xs {
            for &m in &ms {
                let x = black_box(x);
                let m = black_box(m);
                h.u64(u64::from(_bzhi_u32(x as u32, m as u32)));
                h.u64(_bzhi_u64(x, m as u32));
                h.u64(u64::from(_pdep_u32(x as u32, m as u32)));
                h.u64(_pdep_u64(x, m));
                h.u64(u64::from(_pext_u32(x as u32, m as u32)));
                h.u64(_pext_u64(x, m));
                // Aliased operands (src == mask/idx)
                h.u64(u64::from(_bzhi_u32(x as u32, x as u32)));
                h.u64(_bzhi_u64(x, x as u32));
                h.u64(u64::from(_pdep_u32(x as u32, x as u32)));
                h.u64(_pdep_u64(x, x));
                h.u64(u64::from(_pext_u32(x as u32, x as u32)));
                h.u64(_pext_u64(x, x));
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "ssse3,sse4.1")]
    unsafe fn test_ssse3_sse41_binary(h: &mut Hasher) {
        let vecs: [[u8; 16]; 6] = [
            [0; 16],
            [0xff; 16],
            [0x80, 0x7f, 0x00, 0x01, 0xff, 0xfe, 0x02, 0x81, 0x40, 0xc0, 0x10, 0xf0, 0x55, 0xaa, 0x33, 0xcc],
            [0x00, 0x01, 0xff, 0x80, 0x7f, 0x00, 0xfe, 0x02, 0x80, 0x00, 0x01, 0xff, 0x7f, 0x80, 0x00, 0x01],
            [0xff, 0x7f, 0xff, 0x80, 0xff, 0x7f, 0xff, 0x80, 0x00, 0x80, 0x00, 0x80, 0xab, 0xcd, 0xef, 0x12],
            [0x00, 0x00, 0x00, 0x80, 0xff, 0xff, 0xff, 0x7f, 0x00, 0x00, 0x01, 0x00, 0xff, 0xff, 0x00, 0x00],
        ];
        for &a in &vecs {
            for &b in &vecs {
                let va: __m128i = black_box(transmute(a));
                let vb: __m128i = black_box(transmute(b));
                h.m128i(_mm_sign_epi8(va, vb));
                h.m128i(_mm_sign_epi16(va, vb));
                h.m128i(_mm_sign_epi32(va, vb));
                h.m128i(_mm_maddubs_epi16(va, vb));
                h.m128i(_mm_mulhrs_epi16(va, vb));
                h.m128i(_mm_packus_epi32(va, vb));
                // Self-aliased
                h.m128i(_mm_sign_epi8(va, va));
                h.m128i(_mm_maddubs_epi16(va, va));
                h.m128i(_mm_packus_epi32(va, va));
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn test_avx2_halves(h: &mut Hasher) {
        let a: [u8; 32] = std::array::from_fn(|i| ((i * 37 + 13) & 0xff) as u8);
        let b: [u8; 32] = std::array::from_fn(|i| 0x80u8.wrapping_add((i * 53) as u8));
        let va: __m256i = black_box(transmute(a));
        let vb: __m256i = black_box(transmute(b));
        h.m256i(_mm256_sign_epi8(va, vb));
        h.m256i(_mm256_sign_epi16(va, vb));
        h.m256i(_mm256_sign_epi32(va, vb));
        h.m256i(_mm256_maddubs_epi16(va, vb));
        h.m256i(_mm256_mulhrs_epi16(va, vb));
        h.m256i(_mm256_packus_epi32(va, vb));
        // MPSADBW 256-bit: low half uses imm[2:0], high half uses imm[5:3]
        h.m256i(_mm256_mpsadbw_epu8::<0b000_000>(va, vb));
        h.m256i(_mm256_mpsadbw_epu8::<0b101_010>(va, vb));
        h.m256i(_mm256_mpsadbw_epu8::<0b111_001>(va, vb));
        h.m256i(_mm256_mpsadbw_epu8::<0b011_110>(va, vb));
        // AVX 256-bit round & dpps
        let fa: __m256 = black_box(transmute([-2.5f32, -1.5, -0.5, 0.5, 1.5, 2.5, 3.25, -3.75]));
        let fb: __m256 = black_box(transmute([1.5f32, -2.0, 3.0, 4.0, -5.0, 0.5, 2.25, -1.25]));
        let da: __m256d = black_box(transmute([-2.5f64, 1.5, 0.5, -0.5]));
        h.m256(_mm256_round_ps::<0x08>(fa));
        h.m256(_mm256_round_ps::<0x09>(fa));
        h.m256(_mm256_round_ps::<0x0a>(fa));
        h.m256(_mm256_round_ps::<0x0b>(fa));
        h.m256d(_mm256_round_pd::<0x08>(da));
        h.m256d(_mm256_round_pd::<0x09>(da));
        h.m256d(_mm256_round_pd::<0x0a>(da));
        h.m256d(_mm256_round_pd::<0x0b>(da));
        h.m256(_mm256_dp_ps::<0x7d>(fa, fb));
        h.m256(_mm256_dp_ps::<0xff>(fa, fb));
    }

    macro_rules! round_all_16 {
        ($h:expr, $fa:expr, $fb:expr, $da:expr, $db:expr, $($imm:literal),+) => {
            $(
                $h.m128(_mm_round_ps::<$imm>($fa));
                $h.m128d(_mm_round_pd::<$imm>($da));
                $h.m128(_mm_round_ss::<$imm>($fa, $fb));
                $h.m128d(_mm_round_sd::<$imm>($da, $db));
            )+
        };
    }

    #[inline(never)]
    #[allow(deprecated)]
    #[target_feature(enable = "sse4.1")]
    unsafe fn test_sse41_round(h: &mut Hasher) {
        let f_cases: [([f32; 4], [f32; 4]); 5] = [
            ([0.0, -0.0, 0.5, -0.5], [1.5, 10.0, 20.0, 30.0]),
            ([1.5, 2.5, -1.5, -2.5], [-2.5, -1.0, 2.0, -3.0]),
            ([0.1, -0.1, 3.7, -3.7], [3.25, 4.0, 5.0, 6.0]),
            ([f32::INFINITY, f32::NEG_INFINITY, 8388609.0, 1e20], [-0.25, 7.0, 8.0, 9.0]),
            ([f32::from_bits(0x7fc0_0001), -0.0, 0.0, 1.25], [f32::from_bits(0x7fc0_0002), 1.0, 2.0, 3.0]),
        ];
        let d_cases: [([f64; 2], [f64; 2]); 5] = [
            ([0.0, -0.0], [0.5, 10.0]),
            ([1.5, 2.5], [-1.5, -20.0]),
            ([-2.5, 3.7], [0.25, 30.0]),
            ([f64::INFINITY, f64::NEG_INFINITY], [-0.25, 40.0]),
            ([f64::from_bits(0x7ff8_0000_0000_0001), -0.0], [f64::from_bits(0x7ff8_0000_0000_0002), 50.0]),
        ];
        for (&(fa, fb), &(da, db)) in f_cases.iter().zip(&d_cases) {
            let fa: __m128 = black_box(transmute(fa));
            let fb: __m128 = black_box(transmute(fb));
            let da: __m128d = black_box(transmute(da));
            let db: __m128d = black_box(transmute(db));
            round_all_16!(h, fa, fb, da, db, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            // Aliased scalar round
            h.m128(_mm_round_ss::<9>(fa, fa));
            h.m128d(_mm_round_sd::<10>(da, da));
        }
        // Verify MXCSR rounding mode override (imm & 4 != 0) on real hardware.
        let saved_csr = _mm_getcsr();
        for rc in [_MM_ROUND_DOWN, _MM_ROUND_UP, _MM_ROUND_TOWARD_ZERO, _MM_ROUND_NEAREST] {
            _mm_setcsr((saved_csr & !_MM_ROUND_MASK) | rc);
            let fa: __m128 = black_box(transmute([0.25f32, -0.25, 1.5, -1.5]));
            let fb: __m128 = black_box(transmute([-0.75f32, 1.0, 2.0, 3.0]));
            let da: __m128d = black_box(transmute([0.25f64, -0.25]));
            let db: __m128d = black_box(transmute([1.75f64, 9.0]));
            h.m128(_mm_round_ps::<4>(fa));
            h.m128(_mm_round_ps::<12>(fa));
            h.m128d(_mm_round_pd::<4>(da));
            h.m128d(_mm_round_pd::<12>(da));
            h.m128(_mm_round_ss::<4>(fa, fb));
            h.m128(_mm_round_ss::<12>(fa, fb));
            h.m128d(_mm_round_sd::<4>(da, db));
            h.m128d(_mm_round_sd::<12>(da, db));
        }
        _mm_setcsr(saved_csr);
    }

    #[inline(never)]
    #[target_feature(enable = "sse4.1")]
    unsafe fn test_sse41_insertps_dp_mpsadbw_phminposuw(h: &mut Hasher) {
        let fa: __m128 = black_box(transmute([1.5f32, -2.25, 3.0, -0.0]));
        let fb: __m128 = black_box(transmute([-4.0f32, 0.5, -1.25, 7.0]));
        h.m128(_mm_insert_ps::<0x00>(fa, fb));
        h.m128(_mm_insert_ps::<0x41>(fa, fb));
        h.m128(_mm_insert_ps::<0x92>(fa, fb));
        h.m128(_mm_insert_ps::<0xd5>(fa, fb));
        h.m128(_mm_insert_ps::<0xfe>(fa, fb));
        h.m128(_mm_insert_ps::<0x0f>(fa, fb));
        h.m128(_mm_insert_ps::<0x65>(fa, fa));

        h.m128(_mm_dp_ps::<0x00>(fa, fb));
        h.m128(_mm_dp_ps::<0xff>(fa, fb));
        h.m128(_mm_dp_ps::<0xf1>(fa, fb));
        h.m128(_mm_dp_ps::<0x31>(fa, fb));
        h.m128(_mm_dp_ps::<0xa6>(fa, fb));
        h.m128(_mm_dp_ps::<0x0f>(fa, fb));

        let da: __m128d = black_box(transmute([1.5f64, -2.75]));
        let db: __m128d = black_box(transmute([3.25f64, -0.0]));
        h.m128d(_mm_dp_pd::<0x00>(da, db));
        h.m128d(_mm_dp_pd::<0x33>(da, db));
        h.m128d(_mm_dp_pd::<0x12>(da, db));
        h.m128d(_mm_dp_pd::<0x21>(da, db));
        h.m128d(_mm_dp_pd::<0x31>(da, db));

        let ma: __m128i = black_box(transmute([1u8, 255, 0, 128, 64, 32, 16, 8, 200, 100, 50, 25, 12, 6, 3, 254]));
        let mb: __m128i = black_box(transmute([250u8, 5, 127, 129, 0, 255, 42, 99, 10, 20, 30, 40, 240, 230, 220, 210]));
        h.m128i(_mm_mpsadbw_epu8::<0>(ma, mb));
        h.m128i(_mm_mpsadbw_epu8::<1>(ma, mb));
        h.m128i(_mm_mpsadbw_epu8::<2>(ma, mb));
        h.m128i(_mm_mpsadbw_epu8::<3>(ma, mb));
        h.m128i(_mm_mpsadbw_epu8::<4>(ma, mb));
        h.m128i(_mm_mpsadbw_epu8::<5>(ma, mb));
        h.m128i(_mm_mpsadbw_epu8::<6>(ma, mb));
        h.m128i(_mm_mpsadbw_epu8::<7>(ma, mb));

        for words in [
            [0u16, 1, 2, 3, 4, 5, 6, 7],
            [65535, 65534, 65533, 65532, 65531, 65530, 65529, 0],
            [500, 100, 100, 200, 100, 300, 400, 100],
            [65535; 8],
            [42, 41, 40, 39, 38, 37, 36, 35],
        ] {
            let v: __m128i = black_box(transmute(words));
            h.m128i(_mm_minpos_epu16(v));
        }
    }

    #[inline(never)]
    #[target_feature(enable = "sse3")]
    unsafe fn test_sse3_lddqu(h: &mut Hasher) {
        let buf: [u8; 64] = black_box(std::array::from_fn(|i| ((i * 19 + 7) & 0xff) as u8));
        for off in 0..16 {
            let ptr = buf.as_ptr().add(off).cast::<__m128i>();
            h.m128i(_mm_lddqu_si128(ptr));
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx")]
    unsafe fn test_avx_lddqu256(h: &mut Hasher) {
        let buf: [u8; 64] = black_box(std::array::from_fn(|i| ((i * 23 + 11) & 0xff) as u8));
        for off in 0..16 {
            let ptr = buf.as_ptr().add(off).cast::<__m256i>();
            h.m256i(_mm256_lddqu_si256(ptr));
        }
    }

    pub fn run() {
        let native = std::env::args().any(|a| a == "--native");
        let mut h = Hasher::new();
        if native || is_x86_feature_detected!("bmi1") {
            unsafe { test_bmi1(&mut h) };
        }
        if native || is_x86_feature_detected!("bmi2") {
            unsafe { test_bmi2(&mut h) };
        }
        if native || (is_x86_feature_detected!("ssse3") && is_x86_feature_detected!("sse4.1")) {
            unsafe {
                test_ssse3_sse41_binary(&mut h);
                test_sse41_round(&mut h);
                test_sse41_insertps_dp_mpsadbw_phminposuw(&mut h);
            }
        }
        if native || is_x86_feature_detected!("sse3") {
            unsafe { test_sse3_lddqu(&mut h) };
        }
        if native || is_x86_feature_detected!("avx") {
            unsafe { test_avx_lddqu256(&mut h) };
        }
        if native || is_x86_feature_detected!("avx2") {
            unsafe { test_avx2_halves(&mut h) };
        }
        println!("x86_simd_phase1a native={native} hash={:016x}", h.0);
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
