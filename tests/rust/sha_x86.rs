#[cfg(target_arch = "x86_64")]
mod x86 {
use std::{arch::x86_64::*, hint::black_box, mem::transmute};

// Index 0 is the lowest dword; the SDM calls dword 3 the first word (W0 / A).
type V = [u32; 4];

#[inline(never)]
#[target_feature(enable = "sha")]
unsafe fn hw(op: usize, a: V, b: V, k: V) -> V {
    unsafe {
        let (a, b, k): (__m128i, __m128i, __m128i) = (transmute(a), transmute(b), transmute(k));
        let r = match op {
            0 => _mm_sha1msg1_epu32(a, b),
            1 => _mm_sha1msg2_epu32(a, b),
            2 => _mm_sha1nexte_epu32(a, b),
            3 => _mm_sha1rnds4_epu32::<0>(a, b),
            4 => _mm_sha1rnds4_epu32::<1>(a, b),
            5 => _mm_sha1rnds4_epu32::<2>(a, b),
            6 => _mm_sha1rnds4_epu32::<3>(a, b),
            7 => _mm_sha256msg1_epu32(a, b),
            8 => _mm_sha256msg2_epu32(a, b),
            _ => _mm_sha256rnds2_epu32(a, b, k),
        };
        transmute(r)
    }
}

fn s0(x: u32) -> u32 { x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3) }
fn s1(x: u32) -> u32 { x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10) }
fn big0(x: u32) -> u32 { x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22) }
fn big1(x: u32) -> u32 { x.rotate_right(6) ^ x.rotate_right(11) ^ x.rotate_right(25) }

// Plain-Rust models following the SDM pseudo-code.
fn model(op: usize, a: V, b: V, k: V) -> V {
    match op {
        0 => {
            let (w0, w1, w2, w3, w4, w5) = (a[3], a[2], a[1], a[0], b[3], b[2]);
            [w5 ^ w3, w4 ^ w2, w3 ^ w1, w2 ^ w0]
        }
        1 => {
            let (w13, w14, w15) = (b[2], b[1], b[0]);
            let w16 = (a[3] ^ w13).rotate_left(1);
            let w17 = (a[2] ^ w14).rotate_left(1);
            let w18 = (a[1] ^ w15).rotate_left(1);
            let w19 = (a[0] ^ w16).rotate_left(1);
            [w19, w18, w17, w16]
        }
        2 => [b[0], b[1], b[2], b[3].wrapping_add(a[3].rotate_left(30))],
        3..=6 => {
            let func = op - 3;
            let kc = [0x5a827999u32, 0x6ed9eba1, 0x8f1bbcdc, 0xca62c1d6][func];
            let (mut ra, mut rb, mut rc, mut rd, mut re) = (a[3], a[2], a[1], a[0], 0u32);
            for w in [b[3], b[2], b[1], b[0]] {
                let f = match func {
                    0 => (rb & rc) | (!rb & rd),
                    2 => (rb & rc) | (rb & rd) | (rc & rd),
                    _ => rb ^ rc ^ rd,
                };
                let t = ra.rotate_left(5).wrapping_add(f).wrapping_add(re)
                    .wrapping_add(w).wrapping_add(kc);
                re = rd;
                rd = rc;
                rc = rb.rotate_left(30);
                rb = ra;
                ra = t;
            }
            [rd, rc, rb, ra]
        }
        7 => {
            let (w0, w1, w2, w3, w4) = (a[0], a[1], a[2], a[3], b[0]);
            [w0.wrapping_add(s0(w1)), w1.wrapping_add(s0(w2)), w2.wrapping_add(s0(w3)), w3.wrapping_add(s0(w4))]
        }
        8 => {
            let (w14, w15) = (b[2], b[3]);
            let w16 = a[0].wrapping_add(s1(w14));
            let w17 = a[1].wrapping_add(s1(w15));
            let w18 = a[2].wrapping_add(s1(w16));
            let w19 = a[3].wrapping_add(s1(w17));
            [w16, w17, w18, w19]
        }
        _ => {
            let (mut ra, mut rb, mut rc, mut rd) = (b[3], b[2], a[3], a[2]);
            let (mut re, mut rf, mut rg, mut rh) = (b[1], b[0], a[1], a[0]);
            for wk in [k[0], k[1]] {
                let ch = (re & rf) ^ (!re & rg);
                let maj = (ra & rb) ^ (ra & rc) ^ (rb & rc);
                let t1 = rh.wrapping_add(big1(re)).wrapping_add(ch).wrapping_add(wk);
                let t2 = big0(ra).wrapping_add(maj);
                rh = rg;
                rg = rf;
                rf = re;
                re = rd.wrapping_add(t1);
                rd = rc;
                rc = rb;
                rb = ra;
                ra = t1.wrapping_add(t2);
            }
            [rf, re, rb, ra]
        }
    }
}

const NAMES: [&str; 10] = [
    "sha1msg1", "sha1msg2", "sha1nexte", "sha1rnds4/0", "sha1rnds4/1", "sha1rnds4/2",
    "sha1rnds4/3", "sha256msg1", "sha256msg2", "sha256rnds2",
];

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[inline(never)]
#[target_feature(enable = "sha,ssse3,sse4.1")]
unsafe fn sha256_block(state: &mut [u32; 8], block: &[u8; 64]) {
    unsafe {
        let mask = _mm_set_epi64x(0x0c0d0e0f08090a0b, 0x0405060700010203);
        let mut tmp = _mm_loadu_si128(state.as_ptr().cast());
        let mut s1 = _mm_loadu_si128(state.as_ptr().add(4).cast());
        tmp = _mm_shuffle_epi32::<0xB1>(tmp);
        s1 = _mm_shuffle_epi32::<0x1B>(s1);
        let mut s0 = _mm_alignr_epi8::<8>(tmp, s1);
        s1 = _mm_blend_epi16::<0xF0>(s1, tmp);
        let (save0, save1) = (s0, s1);
        let mut w = [_mm_setzero_si128(); 16];
        for i in 0..16 {
            w[i] = if i < 4 {
                _mm_shuffle_epi8(_mm_loadu_si128(block.as_ptr().add(16 * i).cast()), mask)
            } else {
                let t = _mm_add_epi32(
                    _mm_sha256msg1_epu32(w[i - 4], w[i - 3]),
                    _mm_alignr_epi8::<4>(w[i - 1], w[i - 2]),
                );
                _mm_sha256msg2_epu32(t, w[i - 1])
            };
            let m = _mm_add_epi32(w[i], _mm_loadu_si128(K256.as_ptr().add(4 * i).cast()));
            s1 = _mm_sha256rnds2_epu32(s1, s0, m);
            let m = _mm_shuffle_epi32::<0x0E>(m);
            s0 = _mm_sha256rnds2_epu32(s0, s1, m);
        }
        s0 = _mm_add_epi32(s0, save0);
        s1 = _mm_add_epi32(s1, save1);
        tmp = _mm_shuffle_epi32::<0x1B>(s0);
        s1 = _mm_shuffle_epi32::<0xB1>(s1);
        s0 = _mm_blend_epi16::<0xF0>(tmp, s1);
        s1 = _mm_alignr_epi8::<8>(s1, tmp);
        _mm_storeu_si128(state.as_mut_ptr().cast(), s0);
        _mm_storeu_si128(state.as_mut_ptr().add(4).cast(), s1);
    }
}

#[inline(never)]
#[target_feature(enable = "sha,ssse3,sse4.1")]
unsafe fn sha1_block(state: &mut [u32; 5], block: &[u8; 64]) {
    unsafe {
        let mask = _mm_set_epi64x(0x0001020304050607, 0x08090a0b0c0d0e0f);
        let mut abcd = _mm_shuffle_epi32::<0x1B>(_mm_loadu_si128(state.as_ptr().cast()));
        let e_save = _mm_set_epi32(state[4] as i32, 0, 0, 0);
        let abcd_save = abcd;
        let mut prev = abcd;
        let mut w = [_mm_setzero_si128(); 20];
        for i in 0..20 {
            w[i] = if i < 4 {
                _mm_shuffle_epi8(_mm_loadu_si128(block.as_ptr().add(16 * i).cast()), mask)
            } else {
                let t = _mm_xor_si128(_mm_sha1msg1_epu32(w[i - 4], w[i - 3]), w[i - 2]);
                _mm_sha1msg2_epu32(t, w[i - 1])
            };
            let e = if i == 0 { _mm_add_epi32(e_save, w[0]) } else { _mm_sha1nexte_epu32(prev, w[i]) };
            prev = abcd;
            abcd = match i / 5 {
                0 => _mm_sha1rnds4_epu32::<0>(abcd, e),
                1 => _mm_sha1rnds4_epu32::<1>(abcd, e),
                2 => _mm_sha1rnds4_epu32::<2>(abcd, e),
                _ => _mm_sha1rnds4_epu32::<3>(abcd, e),
            };
        }
        let e = _mm_sha1nexte_epu32(prev, e_save);
        abcd = _mm_add_epi32(abcd, abcd_save);
        _mm_storeu_si128(state.as_mut_ptr().cast(), _mm_shuffle_epi32::<0x1B>(abcd));
        state[4] = _mm_extract_epi32::<3>(e) as u32;
    }
}

fn next(state: &mut u64) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 16) as u32
}

pub fn run() {
    let has = is_x86_feature_detected!("sha")
        && is_x86_feature_detected!("ssse3")
        && is_x86_feature_detected!("sse4.1");
    // `force` runs the instructions without the feature check (for a build
    // that hides CPU features from `cpuid` but lowers the intrinsics).
    let force = std::env::args().any(|s| s == "force");
    let mut hash = 0u64;
    if has || force {
        let mut rng = 0x9e3779b97f4a7c15u64;
        let edge = [0u32, !0, 1, 0x80000000, 0x7fffffff, 0x5a827999, 0xdeadbeef];
        for round in 0..3000 {
            let mut next_v = || -> V {
                std::array::from_fn(|_| {
                    let r = next(&mut rng);
                    if round < 64 { edge[(r as usize) % edge.len()] } else { r }
                })
            };
            let (a, b, k) = (black_box(next_v()), black_box(next_v()), black_box(next_v()));
            for op in 0..10 {
                let got = unsafe { hw(black_box(op), a, b, k) };
                let want = model(op, a, b, k);
                assert_eq!(got, want, "{} a={a:08x?} b={b:08x?} k={k:08x?}", NAMES[op]);
                for x in got {
                    hash = hash.rotate_left(5) ^ x as u64;
                }
            }
        }
        let mut block = [0u8; 64];
        block[..3].copy_from_slice(b"abc");
        block[3] = 0x80;
        block[63] = 24;
        let block = black_box(block);
        let mut h256 = [
            0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
            0x5be0cd19,
        ];
        unsafe { sha256_block(&mut h256, &block) };
        assert_eq!(
            h256,
            [0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223, 0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad],
            "sha256(abc)"
        );
        let mut h1 = [0x67452301u32, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
        unsafe { sha1_block(&mut h1, &block) };
        assert_eq!(
            h1,
            [0xa9993e36, 0x4706816a, 0xba3e2571, 0x7850c26c, 0x9cd0d89d],
            "sha1(abc)"
        );
        for x in h256.into_iter().chain(h1) {
            hash = hash.rotate_left(5) ^ x as u64;
        }
    }
    println!("sha: {} {hash:016x}", has || force);
}

}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
