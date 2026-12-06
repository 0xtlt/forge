// SSE2 as hashbrown and memchr use it: unaligned loads, byte compares and
// `movemask` (`simd_bitmask`) of every lane width. Prints the same on every
// target through a scalar model, so the output is also checked against it.

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "pclmulqdq")]
    pub unsafe fn check_clmul() {
        let (a, b) = std::hint::black_box(([3u64, 0x8000_0000_0000_0001], [7u64, u64::MAX]));
        let (x, y) = unsafe { (_mm_loadu_si128(a.as_ptr().cast()), _mm_loadu_si128(b.as_ptr().cast())) };
        let products = [_mm_clmulepi64_si128::<0>(x, y), _mm_clmulepi64_si128::<1>(x, y),
                        _mm_clmulepi64_si128::<16>(x, y), _mm_clmulepi64_si128::<17>(x, y)];
        for (i, product) in products.into_iter().enumerate() {
            let mut expected = 0u128;
            for k in 0..64 {
                if (b[i / 2] >> k) & 1 != 0 { expected ^= u128::from(a[i % 2]) << k; }
            }
            assert_eq!(unsafe { std::mem::transmute::<__m128i, u128>(product) }, expected);
        }
    }

    fn check_packed(a: &[u8], mask: &[u8], shuffled: &[u8], unsigned: &[u16], signed: &[i16]) {
        for (i, &index) in mask.iter().enumerate() {
            let expected = if index & 0x80 != 0 { 0 } else { a[(i & !15) + usize::from(index & 15)] };
            assert_eq!(shuffled[i], expected);
        }
        for i in 0..unsigned.len() {
            let x = u16::from_le_bytes([a[2 * i], a[2 * i + 1]]);
            let y = u16::from_le_bytes([mask[2 * i], mask[2 * i + 1]]);
            assert_eq!(unsigned[i], ((u32::from(x) * u32::from(y)) >> 16) as u16);
            assert_eq!(signed[i], ((i32::from(x as i16) * i32::from(y as i16)) >> 16) as i16);
        }
    }

    #[target_feature(enable = "ssse3")]
    pub unsafe fn check_packed128(a: &[u8; 32], mask: &[u8; 32]) {
        unsafe {
            let x = _mm_loadu_si128(a.as_ptr().cast());
            let y = _mm_loadu_si128(mask.as_ptr().cast());
            let shuffled: [u8; 16] = std::mem::transmute(_mm_shuffle_epi8(x, y));
            let unsigned: [u16; 8] = std::mem::transmute(_mm_mulhi_epu16(x, y));
            let signed: [i16; 8] = std::mem::transmute(_mm_mulhi_epi16(x, y));
            check_packed(&a[..16], &mask[..16], &shuffled, &unsigned, &signed);
            let sign: [i8; 16] = std::mem::transmute(_mm_sign_epi8(x, y));
            check_sign(&a[..16], &mask[..16], &sign);
            let avg: [u8; 16] = std::mem::transmute(_mm_avg_epu8(x, y));
            assert_eq!(avg, std::array::from_fn(|i| ((u16::from(a[i]) + u16::from(mask[i]) + 1) >> 1) as u8));
            let loaded: [u8; 16] = std::mem::transmute(_mm_lddqu_si128(a.as_ptr().add(1).cast()));
            assert_eq!(loaded[..], a[1..17]);
            let madd: [i16; 8] = std::mem::transmute(_mm_maddubs_epi16(x, y));
            let rounded: [i16; 8] = std::mem::transmute(_mm_mulhrs_epi16(x, y));
            check_madd_mulhrs(&a[..16], &mask[..16], &madd, &rounded);
        }
    }

    fn check_sign(a: &[u8], mask: &[u8], sign: &[i8]) {
        for i in 0..sign.len() {
            let (x, y) = (a[i] as i8, mask[i] as i8);
            assert_eq!(sign[i], if y < 0 { x.wrapping_neg() } else if y == 0 { 0 } else { x });
        }
    }

    fn check_madd_mulhrs(a: &[u8], mask: &[u8], madd: &[i16], rounded: &[i16]) {
        for i in 0..madd.len() {
            let pair = |j: usize| i32::from(a[j]) * i32::from(mask[j] as i8);
            assert_eq!(madd[i], (pair(2 * i) + pair(2 * i + 1)).clamp(-32768, 32767) as i16);
            let x = i32::from(i16::from_le_bytes([a[2 * i], a[2 * i + 1]]));
            let y = i32::from(i16::from_le_bytes([mask[2 * i], mask[2 * i + 1]]));
            assert_eq!(rounded[i], (((x * y >> 14) + 1) >> 1) as i16);
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn check_packed256(a: &[u8; 32], mask: &[u8; 32]) {
        unsafe {
            let x = _mm256_loadu_si256(a.as_ptr().cast());
            let y = _mm256_loadu_si256(mask.as_ptr().cast());
            let shuffled: [u8; 32] = std::mem::transmute(_mm256_shuffle_epi8(x, y));
            let unsigned: [u16; 16] = std::mem::transmute(_mm256_mulhi_epu16(x, y));
            let signed: [i16; 16] = std::mem::transmute(_mm256_mulhi_epi16(x, y));
            check_packed(a, mask, &shuffled, &unsigned, &signed);
            // Guarded AVX code calls these (rand_chacha does); `x` and `y` are
            // still used below.
            _mm256_zeroupper();
            let sum: [u8; 32] = std::mem::transmute(_mm256_add_epi8(x, y));
            let diff: [u8; 32] = std::mem::transmute(_mm256_sub_epi8(x, y));
            assert_eq!(sum, std::array::from_fn(|i| a[i].wrapping_add(mask[i])));
            assert_eq!(diff, std::array::from_fn(|i| a[i].wrapping_sub(mask[i])));
            let bits = _mm256_movemask_epi8(x) as u32;
            let expected = a.iter().enumerate().fold(0, |m, (i, b)| m | (u32::from(b >> 7) << i));
            assert_eq!(bits, expected);
            assert_eq!(_mm256_movemask_epi8(_mm256_cmpeq_epi64(x, x)), -1);
            let sign: [i8; 32] = std::mem::transmute(_mm256_sign_epi8(x, y));
            check_sign(a, mask, &sign);
            let avg: [u8; 32] = std::mem::transmute(_mm256_avg_epu8(x, y));
            assert_eq!(avg, std::array::from_fn(|i| ((u16::from(a[i]) + u16::from(mask[i]) + 1) >> 1) as u8));
            let loaded: [u8; 32] = std::mem::transmute(_mm256_lddqu_si256(a.as_ptr().cast()));
            assert_eq!(loaded, *a);
            let madd: [i16; 16] = std::mem::transmute(_mm256_maddubs_epi16(x, y));
            let rounded: [i16; 16] = std::mem::transmute(_mm256_mulhrs_epi16(x, y));
            check_madd_mulhrs(a, mask, &madd, &rounded);
            _mm256_zeroall();
        }
    }

    fn wide<T: Copy + Into<i64>, const N: usize>(v: [T; N]) -> Vec<i64> {
        v.iter().map(|&x| x.into()).collect()
    }

    // Saturating pack: in each 128-bit half, `a`'s lanes then `b`'s.
    fn pack_model(a: &[i64], b: &[i64], per_half: usize, lo: i64, hi: i64) -> Vec<i64> {
        a.chunks(per_half).zip(b.chunks(per_half)).flat_map(|(x, y)| x.iter().chain(y)).map(|&v| v.clamp(lo, hi)).collect()
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn check_pack_shift(a: &[u8; 32], mask: &[u8; 32]) {
        unsafe {
            let x = _mm256_loadu_si256(a.as_ptr().cast());
            let y = _mm256_loadu_si256(mask.as_ptr().cast());
            let (x1, y1) = (_mm256_castsi256_si128(x), _mm256_castsi256_si128(y));
            let words = |v: &[u8; 32]| -> Vec<i64> { (0..16).map(|i| i64::from(i16::from_le_bytes([v[2 * i], v[2 * i + 1]]))).collect() };
            let dwords = |v: &[u8; 32]| -> Vec<i64> { (0..8).map(|i| i64::from(i32::from_le_bytes([v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]]))).collect() };
            let (wa, wb, da, db) = (words(a), words(mask), dwords(a), dwords(mask));
            assert_eq!(wide(std::mem::transmute::<_, [i8; 32]>(_mm256_packs_epi16(x, y))), pack_model(&wa, &wb, 8, -128, 127));
            assert_eq!(wide(std::mem::transmute::<_, [u8; 32]>(_mm256_packus_epi16(x, y))), pack_model(&wa, &wb, 8, 0, 255));
            assert_eq!(wide(std::mem::transmute::<_, [i16; 16]>(_mm256_packs_epi32(x, y))), pack_model(&da, &db, 4, -32768, 32767));
            assert_eq!(wide(std::mem::transmute::<_, [u16; 16]>(_mm256_packus_epi32(x, y))), pack_model(&da, &db, 4, 0, 65535));
            assert_eq!(wide(std::mem::transmute::<_, [i8; 16]>(_mm_packs_epi16(x1, y1))), pack_model(&wa[..8], &wb[..8], 8, -128, 127));
            assert_eq!(wide(std::mem::transmute::<_, [i16; 8]>(_mm_packs_epi32(x1, y1))), pack_model(&da[..4], &db[..4], 4, -32768, 32767));
            assert_eq!(wide(std::mem::transmute::<_, [u16; 8]>(_mm_packus_epi32(x1, y1))), pack_model(&da[..4], &db[..4], 4, 0, 65535));

            let n32 = std::hint::black_box([0u32, 1, 31, 32, 33, 5, u32::MAX, 17]);
            let n64 = std::hint::black_box([0u64, 63, 64, 7]);
            let (c32, c64) = (_mm256_loadu_si256(n32.as_ptr().cast()), _mm256_loadu_si256(n64.as_ptr().cast()));
            let (u32s, u64s): ([u32; 8], [u64; 4]) = (std::mem::transmute(x), std::mem::transmute(x));
            let sllv32: [u32; 8] = std::mem::transmute(_mm256_sllv_epi32(x, c32));
            let srlv32: [u32; 8] = std::mem::transmute(_mm256_srlv_epi32(x, c32));
            let srav32: [i32; 8] = std::mem::transmute(_mm256_srav_epi32(x, c32));
            let sllv32_128: [u32; 4] = std::mem::transmute(_mm_sllv_epi32(x1, _mm256_castsi256_si128(c32)));
            for i in 0..8 {
                let (v, n) = (u32s[i], n32[i]);
                assert_eq!(sllv32[i], if n >= 32 { 0 } else { v << n });
                assert_eq!(srlv32[i], if n >= 32 { 0 } else { v >> n });
                assert_eq!(srav32[i], (v as i32) >> n.min(31));
                if i < 4 { assert_eq!(sllv32_128[i], sllv32[i]); }
            }
            let sllv64: [u64; 4] = std::mem::transmute(_mm256_sllv_epi64(x, c64));
            let srlv64: [u64; 4] = std::mem::transmute(_mm256_srlv_epi64(x, c64));
            let srlv64_128: [u64; 2] = std::mem::transmute(_mm_srlv_epi64(x1, _mm256_castsi256_si128(c64)));
            for i in 0..4 {
                let (v, n) = (u64s[i], n64[i]);
                assert_eq!(sllv64[i], if n >= 64 { 0 } else { v << n });
                assert_eq!(srlv64[i], if n >= 64 { 0 } else { v >> n });
                if i < 2 { assert_eq!(srlv64_128[i], srlv64[i]); }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn check_permute(a: &[u8; 32], mask: &[u8; 32]) {
        unsafe {
            let words: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes([a[4 * i], a[4 * i + 1], a[4 * i + 2], a[4 * i + 3]]));
            let idx: [u32; 8] = std::array::from_fn(|i| u32::from_le_bytes([mask[4 * i], mask[4 * i + 1], mask[4 * i + 2], mask[4 * i + 3]]));
            let x = _mm256_loadu_si256(words.as_ptr().cast());
            let k = _mm256_loadu_si256(idx.as_ptr().cast());
            let permd: [u32; 8] = std::mem::transmute(_mm256_permutevar8x32_epi32(x, k));
            let permps: [u32; 8] = std::mem::transmute(_mm256_permutevar8x32_ps(_mm256_castsi256_ps(x), k));
            let pick = |i: usize| words[(idx[i] & 7) as usize];
            assert_eq!(permd, std::array::from_fn(pick));
            assert_eq!(permps, std::array::from_fn(pick));

            let ps: [u32; 8] = std::mem::transmute(_mm256_permutevar_ps(_mm256_castsi256_ps(x), k));
            assert_eq!(ps, std::array::from_fn(|i| words[i / 4 * 4 + (idx[i] & 3) as usize]));
            let ps128: [u32; 4] = std::mem::transmute(_mm_permutevar_ps(_mm256_castps256_ps128(_mm256_castsi256_ps(x)), _mm256_castsi256_si128(k)));
            assert_eq!(ps128, std::array::from_fn(|i| words[(idx[i] & 3) as usize]));

            let quads: [u64; 4] = std::mem::transmute(x);
            let qidx: [u64; 4] = std::mem::transmute(k);
            let pd: [u64; 4] = std::mem::transmute(_mm256_permutevar_pd(_mm256_castsi256_pd(x), k));
            assert_eq!(pd, std::array::from_fn(|i| quads[i / 2 * 2 + ((qidx[i] >> 1) & 1) as usize]));
            let pd128: [u64; 2] = std::mem::transmute(_mm_permutevar_pd(_mm256_castpd256_pd128(_mm256_castsi256_pd(x)), _mm256_castsi256_si128(k)));
            assert_eq!(pd128, std::array::from_fn(|i| quads[((qidx[i] >> 1) & 1) as usize]));
        }
    }

    // (ZF, CF) of PTEST/VTEST over the bits selected by `keep`.
    fn test_flags(a: &[u64], b: &[u64], keep: u64) -> (i32, i32) {
        let and = a.iter().zip(b).any(|(x, y)| x & y & keep != 0);
        let andn = a.iter().zip(b).any(|(x, y)| !x & y & keep != 0);
        (i32::from(!and), i32::from(!andn))
    }

    #[target_feature(enable = "avx")]
    pub unsafe fn check_test_minpos(a: &[u8; 32], mask: &[u8; 32]) {
        unsafe {
            let q = |v: &[u8; 32]| -> [u64; 4] { std::array::from_fn(|i| u64::from_le_bytes(v[8 * i..8 * i + 8].try_into().unwrap())) };
            let (qa, qm) = (q(a), q(mask));
            let pairs = [(qa, qm), (qa, qa), ([0; 4], qm), (qa, [0; 4]), ([u64::MAX; 4], qm)];
            for (x, y) in pairs {
                let (vx, vy) = (_mm256_loadu_si256(x.as_ptr().cast()), _mm256_loadu_si256(y.as_ptr().cast()));
                let (lx, ly) = (_mm256_castsi256_si128(vx), _mm256_castsi256_si128(vy));
                let nzc = |(z, c): (i32, i32)| i32::from(z == 0 && c == 0);
                assert_eq!(_mm_testnzc_si128(lx, ly), nzc(test_flags(&x[..2], &y[..2], !0)));
                assert_eq!(_mm256_testnzc_si256(vx, vy), nzc(test_flags(&x, &y, !0)));
                let ps = 0x8000_0000_8000_0000;
                let (fx, fy) = (_mm256_castsi256_ps(vx), _mm256_castsi256_ps(vy));
                let (z, c) = test_flags(&x, &y, ps);
                assert_eq!((_mm256_testz_ps(fx, fy), _mm256_testc_ps(fx, fy), _mm256_testnzc_ps(fx, fy)), (z, c, nzc((z, c))));
                assert_eq!(_mm_testnzc_ps(_mm256_castps256_ps128(fx), _mm256_castps256_ps128(fy)), nzc(test_flags(&x[..2], &y[..2], ps)));
                let (dx, dy) = (_mm256_castsi256_pd(vx), _mm256_castsi256_pd(vy));
                let (z, c) = test_flags(&x, &y, 1 << 63);
                assert_eq!((_mm256_testz_pd(dx, dy), _mm256_testc_pd(dx, dy), _mm256_testnzc_pd(dx, dy)), (z, c, nzc((z, c))));
                assert_eq!(_mm_testnzc_pd(_mm256_castpd256_pd128(dx), _mm256_castpd256_pd128(dy)), nzc(test_flags(&x[..2], &y[..2], 1 << 63)));
            }
            for v in [qa, qm, [0; 4], [u64::MAX; 4], [0x0005_0003_0003_0007, 0x0009_0003_0008_0004, 0, 0]] {
                let words: [u16; 8] = std::array::from_fn(|i| (v[i / 4] >> (16 * (i % 4))) as u16);
                let r: [u16; 8] = std::mem::transmute(_mm_minpos_epu16(_mm_loadu_si128(v.as_ptr().cast())));
                let min = *words.iter().min().unwrap();
                let at = words.iter().position(|&w| w == min).unwrap() as u16;
                assert_eq!(r, [min, at, 0, 0, 0, 0, 0, 0]);
            }
        }
    }

    // CRC-32C, bitwise, as `_mm_crc32_*` computes it (no pre/post inversion).
    fn crc32c(mut crc: u32, data: &[u8]) -> u32 {
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = (crc >> 1) ^ if crc & 1 != 0 { 0x82F6_3B78 } else { 0 };
            }
        }
        crc
    }

    #[target_feature(enable = "sse4.2")]
    pub unsafe fn check_crc32() {
        let crcs = std::hint::black_box([0u32, u32::MAX, 0x1234_5678, 0xE306_9283]);
        let data = std::hint::black_box([0u64, u64::MAX, 0x0123_4567_89AB_CDEF, 0x8000_0000_0000_0001]);
        for &c in &crcs {
            for &v in &data {
                let b = v.to_le_bytes();
                assert_eq!(_mm_crc32_u8(c, v as u8), crc32c(c, &b[..1]));
                assert_eq!(_mm_crc32_u16(c, v as u16), crc32c(c, &b[..2]));
                assert_eq!(_mm_crc32_u32(c, v as u32), crc32c(c, &b[..4]));
                let crc64 = _mm_crc32_u64(u64::from(c), v);
                assert_eq!(crc64, u64::from(crc32c(c, &b)));
                assert_eq!(_mm_crc32_u64(0xFFFF_FFFF_0000_0000 | u64::from(c), v), crc64);
            }
        }
        // The standard check value: CRC-32C("123456789") = 0xE3069283.
        assert_eq!(!crc32c(!0, b"123456789"), 0xE306_9283);
    }

    pub fn eq_mask(hay: &[u8], needle: u8) -> u32 {
        assert!(hay.len() >= 16);
        unsafe {
            let v = _mm_loadu_si128(hay.as_ptr() as *const __m128i);
            _mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_set1_epi8(needle as i8))) as u32
        }
    }
    pub fn sign_mask8(b: &[u8; 16]) -> u32 {
        unsafe { _mm_movemask_epi8(_mm_loadu_si128(b.as_ptr() as *const __m128i)) as u32 }
    }
    pub fn sign_mask16(b: &[u8; 16]) -> u32 {
        // The high byte of every 16-bit lane, after an arithmetic shift.
        let m = unsafe { _mm_movemask_epi8(_mm_srai_epi16(_mm_loadu_si128(b.as_ptr() as *const __m128i), 15)) as u32 };
        (0..8).fold(0, |acc, i| acc | ((m >> (2 * i)) & 1) << i)
    }
    pub fn sign_mask32(b: &[u8; 16]) -> u32 {
        unsafe { _mm_movemask_ps(_mm_castsi128_ps(_mm_loadu_si128(b.as_ptr() as *const __m128i))) as u32 }
    }
    pub fn sign_mask64(b: &[u8; 16]) -> u32 {
        unsafe { _mm_movemask_pd(_mm_castsi128_pd(_mm_loadu_si128(b.as_ptr() as *const __m128i))) as u32 }
    }
    /// Index of the first byte with the high bit clear (a full hashbrown group scan).
    pub fn first_full(ctrl: &[u8]) -> Option<usize> {
        for (k, g) in ctrl.chunks_exact(16).enumerate() {
            let m = unsafe { _mm_movemask_epi8(_mm_loadu_si128(g.as_ptr() as *const __m128i)) as u16 };
            if m != 0xffff {
                return Some(k * 16 + (!m).trailing_zeros() as usize);
            }
        }
        None
    }
}

mod model {
    fn signs(b: &[u8], width: usize) -> u32 {
        b.chunks_exact(width).enumerate().fold(0, |acc, (i, l)| acc | ((l[width - 1] >> 7) as u32) << i)
    }
    pub fn eq_mask(hay: &[u8], needle: u8) -> u32 {
        hay[..16].iter().enumerate().fold(0, |acc, (i, &b)| acc | ((b == needle) as u32) << i)
    }
    pub fn sign_mask8(b: &[u8; 16]) -> u32 {
        signs(b, 1)
    }
    pub fn sign_mask16(b: &[u8; 16]) -> u32 {
        signs(b, 2)
    }
    pub fn sign_mask32(b: &[u8; 16]) -> u32 {
        signs(b, 4)
    }
    pub fn sign_mask64(b: &[u8; 16]) -> u32 {
        signs(b, 8)
    }
    pub fn first_full(ctrl: &[u8]) -> Option<usize> {
        ctrl[..ctrl.len() / 16 * 16].iter().position(|&b| b & 0x80 == 0)
    }
}

#[cfg(not(target_arch = "x86_64"))]
use model as sse2;

fn main() {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("pclmulqdq") { unsafe { sse2::check_clmul() } }

    #[cfg(target_arch = "x86_64")]
    {
        let a = std::hint::black_box(std::array::from_fn(|i| (11 * i + 7) as u8));
        let mask = std::hint::black_box(std::array::from_fn(|i| (37 * i + 15) as u8));
        if is_x86_feature_detected!("ssse3") { unsafe { sse2::check_packed128(&a, &mask) } }
        if is_x86_feature_detected!("avx2") { unsafe { sse2::check_packed256(&a, &mask) } }
        if is_x86_feature_detected!("avx2") { unsafe { sse2::check_pack_shift(&a, &mask) } }
        if is_x86_feature_detected!("avx2") { unsafe { sse2::check_permute(&a, &mask) } }
        if is_x86_feature_detected!("avx") { unsafe { sse2::check_test_minpos(&a, &mask) } }
        if is_x86_feature_detected!("sse4.2") { unsafe { sse2::check_crc32() } }
        // `adc`/`sbb`: no feature needed (num-bigint calls these directly).
        use std::arch::x86_64::{_addcarry_u32, _addcarry_u64, _subborrow_u32, _subborrow_u64};
        for &(c, a, b) in std::hint::black_box(&[(0u8, u64::MAX, 1u64), (1, u64::MAX, 0), (1, 5, 7), (0, 0, 0), (1, u64::MAX, u64::MAX), (2, 3, 4)]) {
            let mut out = 0;
            let carry = _addcarry_u64(c, a, b, &mut out);
            let wide = u128::from(a) + u128::from(b) + u128::from(c != 0);
            assert_eq!((carry, out), ((wide >> 64) as u8, wide as u64));
            let borrow = _subborrow_u64(c, a, b, &mut out);
            let (d, o1) = a.overflowing_sub(b);
            let (d, o2) = d.overflowing_sub(u64::from(c != 0));
            assert_eq!((borrow, out), (u8::from(o1 | o2), d));
            let mut out = 0;
            let (a, b) = (a as u32, b as u32);
            let carry = _addcarry_u32(c, a, b, &mut out);
            let wide = u64::from(a) + u64::from(b) + u64::from(c != 0);
            assert_eq!((carry, out), ((wide >> 32) as u8, wide as u32));
            let borrow = _subborrow_u32(c, a, b, &mut out);
            let (d, o1) = a.overflowing_sub(b);
            let (d, o2) = d.overflowing_sub(u32::from(c != 0));
            assert_eq!((borrow, out), (u8::from(o1 | o2), d));
        }
    }

    let mut x = 0x9e3779b97f4a7c15u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut sum = [0u64; 6];
    for round in 0..2000 {
        let mut b = [0u8; 16];
        for (i, v) in b.iter_mut().enumerate() {
            *v = (next() >> (i % 7)) as u8;
            if round % 5 == 0 {
                *v &= 0x83;
            }
        }
        let hay: Vec<u8> = std::hint::black_box(b.to_vec());
        let needle = b[(round % 16) as usize];
        let got = [
            sse2::eq_mask(&hay, needle),
            sse2::sign_mask8(&b),
            sse2::sign_mask16(&b),
            sse2::sign_mask32(&b),
            sse2::sign_mask64(&b),
        ];
        let want = [
            model::eq_mask(&hay, needle),
            model::sign_mask8(&b),
            model::sign_mask16(&b),
            model::sign_mask32(&b),
            model::sign_mask64(&b),
        ];
        assert_eq!(got, want, "round {round}: {b:02x?}");
        for (s, g) in sum.iter_mut().zip(got) {
            *s = s.wrapping_mul(31).wrapping_add(g as u64);
        }
        let mut ctrl = vec![0xffu8; 64];
        let at = (next() % 80) as usize;
        if at < 64 {
            ctrl[at] = (next() & 0x7f) as u8;
        }
        let ctrl = std::hint::black_box(ctrl);
        assert_eq!(sse2::first_full(&ctrl), model::first_full(&ctrl));
        sum[5] = sum[5].wrapping_mul(31).wrapping_add(sse2::first_full(&ctrl).map_or(99, |i| i as u64));
    }
    println!("masks {sum:x?}");

    // The same probing through std's hash map (SwissTable groups).
    let mut m = std::collections::HashMap::new();
    for i in 0..20000u64 {
        *m.entry(i.wrapping_mul(0x9e3779b97f4a7c15) % 5003).or_insert(0u64) += i;
    }
    let mut acc = 0u64;
    for k in 0..6000u64 {
        if let Some(v) = m.get(&k) {
            acc = acc.wrapping_add(*v ^ k);
        }
    }
    m.retain(|k, _| k % 3 != 0);
    println!("map {} {} {}", m.len(), acc, m.values().fold(0u64, |a, v| a.wrapping_add(*v)));
}
