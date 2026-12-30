use super::{Block, Cv, CHUNK, CHUNK_END, CHUNK_START, IV, ORDER};
use core::arch::x86_64::*;

#[target_feature(enable = "ssse3,sse4.1")]
pub(super) unsafe fn compress(cv: &Cv, m: &Block, counter: u64, len: u32, flags: u32) -> Block {
    // SAFETY: SSSE3/SSE4.1 checked by the dispatcher. The loads cover
    // both halves of cv, four quarters of m and the first four IV words.
    // The four stores cover the 16-word output.
    unsafe {
        let a0 = _mm_loadu_si128(cv.as_ptr().cast());
        let b0 = _mm_loadu_si128(cv.as_ptr().add(4).cast());
        let (mut a, mut b) = (a0, b0);
        let mut c = _mm_loadu_si128(IV.as_ptr().cast());
        let mut d = _mm_setr_epi32(
            counter as i32,
            (counter >> 32) as i32,
            len as i32,
            flags as i32,
        );
        let mask16 = _mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
        let mask8 = _mm_setr_epi8(1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12);
        // A lane holds one column of a single state. Leave b (the last
        // row to finish each half-round) in place during diagonalization.
        // Shuffle words in registers instead of gathering them from m.
        macro_rules! shuffle {
            ($x:expr, $y:expr, $imm:literal) => {
                _mm_castps_si128(_mm_shuffle_ps::<$imm>(
                    _mm_castsi128_ps($x),
                    _mm_castsi128_ps($y),
                ))
            };
        }
        let m0 = _mm_loadu_si128(m.as_ptr().cast());
        let m1 = _mm_loadu_si128(m.as_ptr().add(4).cast());
        let m2 = _mm_loadu_si128(m.as_ptr().add(8).cast());
        let m3 = _mm_loadu_si128(m.as_ptr().add(12).cast());
        let mut x = shuffle!(m0, m1, 0x88); // 0 2 4 6
        let mut y = shuffle!(m0, m1, 0xdd); // 1 3 5 7
        let mut z = _mm_shuffle_epi32::<0x93>(shuffle!(m2, m3, 0x88)); // 14 8 10 12
        let mut w = _mm_shuffle_epi32::<0x93>(shuffle!(m2, m3, 0xdd)); // 15 9 11 13
        macro_rules! mix {
            ($msg:ident,$left:literal,$right:literal,$mask:ident) => {{
                a = _mm_add_epi32(_mm_add_epi32(a, $msg), b);
                d = _mm_shuffle_epi8(_mm_xor_si128(d, a), $mask);
                c = _mm_add_epi32(c, d);
                let t = _mm_xor_si128(b, c);
                b = _mm_or_si128(_mm_slli_epi32::<$left>(t), _mm_srli_epi32::<$right>(t));
            }};
        }
        macro_rules! step {
            () => {{
                mix!(x, 20, 12, mask16);
                mix!(y, 25, 7, mask8);
                a = _mm_shuffle_epi32::<0x93>(a);
                c = _mm_shuffle_epi32::<0x39>(c);
                d = _mm_shuffle_epi32::<0x4e>(d);
                mix!(z, 20, 12, mask16);
                mix!(w, 25, 7, mask8);
                a = _mm_shuffle_epi32::<0x39>(a);
                c = _mm_shuffle_epi32::<0x93>(c);
                d = _mm_shuffle_epi32::<0x4e>(d);
            }};
        }
        // Apply the same permutation as ORDER in the four vectors above.
        macro_rules! next {
            () => {{
                let xy = shuffle!(x, y, 0xd9);
                let xzw = shuffle!(x, _mm_blend_epi16::<0xc0>(z, w), 0xe3);
                let wy = _mm_unpacklo_epi32(w, y);
                let zw = shuffle!(z, w, 0x97);
                let yz = _mm_blend_epi16::<0x03>(y, z);
                x = _mm_shuffle_epi32::<0x78>(xy);
                y = _mm_shuffle_epi32::<0xd8>(xzw);
                z = shuffle!(wy, zw, 0x84);
                w = shuffle!(zw, yz, 0x2d);
                step!();
            }};
        }
        step!();
        next!();
        next!();
        next!();
        next!();
        next!();
        next!();
        let mut out = [0; 16];
        _mm_storeu_si128(out.as_mut_ptr().cast(), _mm_xor_si128(a, c));
        _mm_storeu_si128(out.as_mut_ptr().add(4).cast(), _mm_xor_si128(b, d));
        _mm_storeu_si128(out.as_mut_ptr().add(8).cast(), _mm_xor_si128(c, a0));
        _mm_storeu_si128(out.as_mut_ptr().add(12).cast(), _mm_xor_si128(d, b0));
        out
    }
}

#[target_feature(enable = "ssse3,sse4.1")]
pub(super) unsafe fn hash4(key: &Cv, flags: u32, counter: u64, data: &[u8; 4 * CHUNK]) -> [Cv; 4] {
    // SAFETY: checked by the dispatcher. All vector loads and stores
    // cover one 16-byte group within a complete input block or output CV.
    unsafe {
        let transpose = |x: [__m128i; 4]| {
            let a = _mm_unpacklo_epi32(x[0], x[1]);
            let b = _mm_unpackhi_epi32(x[0], x[1]);
            let c = _mm_unpacklo_epi32(x[2], x[3]);
            let d = _mm_unpackhi_epi32(x[2], x[3]);
            [
                _mm_unpacklo_epi64(a, c),
                _mm_unpackhi_epi64(a, c),
                _mm_unpacklo_epi64(b, d),
                _mm_unpackhi_epi64(b, d),
            ]
        };
        let mask16 = _mm_setr_epi8(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
        let mask8 = _mm_setr_epi8(1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12);
        let r16 = |v| _mm_shuffle_epi8(v, mask16);
        let r8 = |v| _mm_shuffle_epi8(v, mask8);
        let r12 = |v| _mm_or_si128(_mm_srli_epi32::<12>(v), _mm_slli_epi32::<20>(v));
        let r7 = |v| _mm_or_si128(_mm_srli_epi32::<7>(v), _mm_slli_epi32::<25>(v));
        let load = |i: usize| {
            let mut words = [_mm_setzero_si128(); 16];
            for j in 0..4 {
                let rows = core::array::from_fn(|lane| {
                    let offset = lane * CHUNK + i * 64 + j * 16;
                    _mm_loadu_si128(data.as_ptr().add(offset).cast())
                });
                words[j * 4..j * 4 + 4].copy_from_slice(&transpose(rows));
            }
            words
        };
        let counters = |shift: u32| {
            let c: [u32; 4] = core::array::from_fn(|i| ((counter + i as u64) >> shift) as u32);
            _mm_loadu_si128(c.as_ptr().cast())
        };
        let lo = counters(0);
        let hi = counters(32);
        let cv = hash_lanes!(
            key,
            flags,
            lo,
            hi,
            load,
            |x| _mm_set1_epi32(x as i32),
            _mm_add_epi32,
            _mm_xor_si128,
            r16,
            r12,
            r8,
            r7
        );
        let mut out = [[0; 8]; 4];
        for (j, group) in cv.chunks_exact(4).enumerate() {
            for (row, value) in out.iter_mut().zip(transpose(group.try_into().unwrap())) {
                _mm_storeu_si128(row.as_mut_ptr().add(4 * j).cast(), value);
            }
        }
        out
    }
}
