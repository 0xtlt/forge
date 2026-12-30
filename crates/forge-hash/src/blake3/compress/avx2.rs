//! Eight independent BLAKE3 chunks or parent nodes per AVX2 batch.
use super::{Cv, CHUNK, CHUNK_END, CHUNK_START, IV, ORDER};
use crate::blake3::PARENT;
use core::arch::x86_64::*;

// Reduce a power of two of eight-chunk batches down to eight CVs. At
// each non-leaf level all eight parent compressions share the same flags
// and zero counter, and each lane consumes one pair of adjacent CVs.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn subtree(
    key: &Cv,
    flags: u32,
    counter: u64,
    data: &[u8],
    ahead: &[u8],
) -> [Cv; 8] {
    // SAFETY: caller checked AVX2. Halving an aligned batch yields two
    // complete subtrees. CVs are contiguous little-endian words on x86.
    unsafe {
        if data.len() == 8 * CHUNK {
            return hash8(key, flags, counter, data, ahead);
        }
        let (left, right) = data.split_at(data.len() / 2);
        let children = [
            subtree(key, flags, counter, left, right),
            subtree(
                key,
                flags,
                counter + (left.len() / CHUNK) as u64,
                right,
                ahead,
            ),
        ];
        let bytes = core::slice::from_raw_parts(children.as_ptr().cast::<u8>(), 8 * 64);
        hash8(key, flags | PARENT, 0, bytes, &[])
    }
}

#[target_feature(enable = "avx2")]
unsafe fn hash8(key: &Cv, flags: u32, counter: u64, data: &[u8], ahead: &[u8]) -> [Cv; 8] {
    let stride = data.len() / 8;
    debug_assert!(stride == CHUNK || stride == 64);
    let blocks = stride / 64;
    // SAFETY: AVX2 checked by the caller. Each lane loads four 16-byte
    // groups per complete block within its stride. Only prefetch the next
    // batch if the entire 8 KiB range is present in the caller's slice.
    unsafe {
        // Interleave words, groups of four, then the 128-bit halves.
        let transpose8 = |x: [__m256i; 8]| {
            let a = _mm256_unpacklo_epi32(x[0], x[1]);
            let b = _mm256_unpackhi_epi32(x[0], x[1]);
            let c = _mm256_unpacklo_epi32(x[2], x[3]);
            let d = _mm256_unpackhi_epi32(x[2], x[3]);
            let e = _mm256_unpacklo_epi32(x[4], x[5]);
            let f = _mm256_unpackhi_epi32(x[4], x[5]);
            let g = _mm256_unpacklo_epi32(x[6], x[7]);
            let h = _mm256_unpackhi_epi32(x[6], x[7]);
            let ac0 = _mm256_unpacklo_epi64(a, c);
            let ac1 = _mm256_unpackhi_epi64(a, c);
            let bd0 = _mm256_unpacklo_epi64(b, d);
            let bd1 = _mm256_unpackhi_epi64(b, d);
            let eg0 = _mm256_unpacklo_epi64(e, g);
            let eg1 = _mm256_unpackhi_epi64(e, g);
            let fh0 = _mm256_unpacklo_epi64(f, h);
            let fh1 = _mm256_unpackhi_epi64(f, h);
            [
                _mm256_permute2x128_si256::<0x20>(ac0, eg0),
                _mm256_permute2x128_si256::<0x20>(ac1, eg1),
                _mm256_permute2x128_si256::<0x20>(bd0, fh0),
                _mm256_permute2x128_si256::<0x20>(bd1, fh1),
                _mm256_permute2x128_si256::<0x31>(ac0, eg0),
                _mm256_permute2x128_si256::<0x31>(ac1, eg1),
                _mm256_permute2x128_si256::<0x31>(bd0, fh0),
                _mm256_permute2x128_si256::<0x31>(bd1, fh1),
            ]
        };
        let mask16 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
        ));
        let mask8 = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12,
        ));
        // Pair chunks 0 and 4, 1 and 5, etc. in the 128-bit halves so
        // four 4x4 transposes need no cross-lane permutes on the input.
        let load = |i: usize| {
            if ahead.len() >= 8 * CHUNK {
                for j in 0..8 {
                    let p = ahead.as_ptr().add(i * 512 + j * 64);
                    _mm_prefetch::<_MM_HINT_T0>(p.cast());
                }
            }
            let mut words = [_mm256_setzero_si256(); 16];
            for group in 0..4 {
                let row = |pair: usize| {
                    let p = data.as_ptr().add(pair * stride + i * 64 + group * 16);
                    let low = _mm_loadu_si128(p.cast());
                    let high = _mm_loadu_si128(p.add(4 * stride).cast());
                    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high)
                };
                let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
                let a = _mm256_unpacklo_epi32(r0, r1);
                let b = _mm256_unpackhi_epi32(r0, r1);
                let c = _mm256_unpacklo_epi32(r2, r3);
                let d = _mm256_unpackhi_epi32(r2, r3);
                words[group * 4] = _mm256_unpacklo_epi64(a, c);
                words[group * 4 + 1] = _mm256_unpackhi_epi64(a, c);
                words[group * 4 + 2] = _mm256_unpacklo_epi64(b, d);
                words[group * 4 + 3] = _mm256_unpackhi_epi64(b, d);
            }
            words
        };
        let counters = |shift: u32| {
            let c: [u32; 8] = core::array::from_fn(|i| {
                if blocks == 1 {
                    0
                } else {
                    ((counter + i as u64) >> shift) as u32
                }
            });
            _mm256_loadu_si256(c.as_ptr().cast())
        };
        let lo = counters(0);
        let hi = counters(32);
        // A YMM register holds one state word across eight lanes. Mix
        // four independent columns or diagonals together. All 16 registers
        // are live, so borrow ymm0 between uses of a0 for both rotations.
        // Each tuple names the registers a,b,c,d and a message index.
        macro_rules! mix4 {
            ($mask:literal, $s:literal, $t:literal,
             $(($a:literal, $b:literal, $c:literal, $d:literal, $m:literal)),+) => {
                concat!(
                    $("vpaddd ymm", $a, ", ymm", $a, ", [{msg} + {m", $m, "}]\n",)+
                    $("vpaddd ymm", $a, ", ymm", $a, ", ymm", $b, "\n",)+
                    $("vpxor ymm", $d, ", ymm", $d, ", ymm", $a, "\n",)+
                    "vmovdqu [{tmp}], ymm0\n",
                    "vmovdqu ymm0, [{", $mask, "}]\n",
                    $("vpshufb ymm", $d, ", ymm", $d, ", ymm0\n",)+
                    $("vpaddd ymm", $c, ", ymm", $c, ", ymm", $d, "\n",)+
                    $("vpxor ymm", $b, ", ymm", $b, ", ymm", $c, "\n",)+
                    $(
                        "vpslld ymm0, ymm", $b, ", ", $t, "\n",
                        "vpsrld ymm", $b, ", ymm", $b, ", ", $s, "\n",
                        "vpor ymm", $b, ", ymm", $b, ", ymm0\n",
                    )+
                    "vmovdqu ymm0, [{tmp}]\n",
                )
            }
        }
        let splat = |x: u32| _mm256_set1_epi32(x as i32);
        let mut cv = key.map(splat);
        let mut tmp = core::mem::MaybeUninit::<__m256i>::uninit();
        for index in 0..blocks {
            let f = flags
                | match (blocks, index) {
                    (1, _) => 0,
                    (_, 0) => CHUNK_START,
                    (_, 15) => CHUNK_END,
                    _ => 0,
                };
            let m = load(index);
            let mut v = [
                cv[0],
                cv[1],
                cv[2],
                cv[3],
                cv[4],
                cv[5],
                cv[6],
                cv[7],
                splat(IV[0]),
                splat(IV[1]),
                splat(IV[2]),
                splat(IV[3]),
                lo,
                hi,
                splat(64),
                splat(f),
            ];
            // SAFETY: all vector registers are declared read/write. ORDER
            // selects one of 16 message vectors. Both masks are 32 bytes.
            // The sole write is to tmp, always before its matching read.
            macro_rules! step {
                ($r:literal) => {{
                    core::arch::asm!(
                        mix4!("r16", 12, 20, (0,4,8,12,0), (1,5,9,13,2), (2,6,10,14,4), (3,7,11,15,6)),
                        mix4!("r8", 7, 25, (0,4,8,12,1), (1,5,9,13,3), (2,6,10,14,5), (3,7,11,15,7)),
                        mix4!("r16", 12, 20, (0,5,10,15,8), (1,6,11,12,10), (2,7,8,13,12), (3,4,9,14,14)),
                        mix4!("r8", 7, 25, (0,5,10,15,9), (1,6,11,12,11), (2,7,8,13,13), (3,4,9,14,15)),
                        msg = in(reg) m.as_ptr(), tmp = in(reg) tmp.as_mut_ptr(),
                        r16 = in(reg) &mask16, r8 = in(reg) &mask8,
                        m0 = const ORDER[$r][0] * 32, m1 = const ORDER[$r][1] * 32,
                        m2 = const ORDER[$r][2] * 32, m3 = const ORDER[$r][3] * 32,
                        m4 = const ORDER[$r][4] * 32, m5 = const ORDER[$r][5] * 32,
                        m6 = const ORDER[$r][6] * 32, m7 = const ORDER[$r][7] * 32,
                        m8 = const ORDER[$r][8] * 32, m9 = const ORDER[$r][9] * 32,
                        m10 = const ORDER[$r][10] * 32, m11 = const ORDER[$r][11] * 32,
                        m12 = const ORDER[$r][12] * 32, m13 = const ORDER[$r][13] * 32,
                        m14 = const ORDER[$r][14] * 32, m15 = const ORDER[$r][15] * 32,
                        inout("ymm0") v[0], inout("ymm1") v[1],
                        inout("ymm2") v[2], inout("ymm3") v[3],
                        inout("ymm4") v[4], inout("ymm5") v[5],
                        inout("ymm6") v[6], inout("ymm7") v[7],
                        inout("ymm8") v[8], inout("ymm9") v[9],
                        inout("ymm10") v[10], inout("ymm11") v[11],
                        inout("ymm12") v[12], inout("ymm13") v[13],
                        inout("ymm14") v[14], inout("ymm15") v[15],
                        options(nostack, preserves_flags),
                    );
                }};
            }
            step!(0);
            step!(1);
            step!(2);
            step!(3);
            step!(4);
            step!(5);
            step!(6);
            cv = core::array::from_fn(|i| _mm256_xor_si256(v[i], v[i + 8]));
        }
        let mut out = [[0; 8]; 8];
        for (row, value) in out.iter_mut().zip(transpose8(cv)) {
            _mm256_storeu_si256(row.as_mut_ptr().cast(), value);
        }
        out
    }
}
