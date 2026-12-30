//! FIPS 180-4, sections 5.1.1 and 6.2, and HMAC per RFC 2104.
use crate::{Digest, IV};

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn compress_soft(state: &mut [u32; 8], blocks: &[u8]) {
    for block in blocks.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (word, bytes) in w.iter_mut().zip(block.chunks_exact(4)) {
            *word = u32::from_be_bytes(bytes.try_into().unwrap());
        }
        for i in 16..64 {
            let x = w[i - 15];
            let y = w[i - 2];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        // Only d and h change. Rotate the names through all eight positions.
        macro_rules! round {
            ($i:expr, $a:ident, $b:ident, $c:ident, $d:ident,
                      $e:ident, $f:ident, $g:ident, $h:ident) => {{
                let sum1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
                let ch = $g ^ ($e & ($f ^ $g));
                let t1 = $h
                    .wrapping_add(sum1)
                    .wrapping_add(ch)
                    .wrapping_add(K[$i])
                    .wrapping_add(w[$i]);
                let sum0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
                let maj = ($a & $b) ^ (($a ^ $b) & $c);
                $d = $d.wrapping_add(t1);
                $h = t1.wrapping_add(sum0).wrapping_add(maj);
            }};
        }
        for i in (0..64).step_by(8) {
            round!(i, a, b, c, d, e, f, g, h);
            round!(i + 1, h, a, b, c, d, e, f, g);
            round!(i + 2, g, h, a, b, c, d, e, f);
            round!(i + 3, f, g, h, a, b, c, d, e);
            round!(i + 4, e, f, g, h, a, b, c, d);
            round!(i + 5, d, e, f, g, h, a, b, c);
            round!(i + 6, c, d, e, f, g, h, a, b);
            round!(i + 7, b, c, d, e, f, g, h, a);
        }
        for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }
}

// Each hardware round uses four consecutive schedule words. Keeping
// the four vectors in a ring avoids expanding the final 16 words again.
#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", target_feature = "sse2")
))]
macro_rules! schedule {
    ($round:ident) => {
        $round!(0, 0, 1, 2, 3);
        $round!(4, 1, 2, 3, 0);
        $round!(8, 2, 3, 0, 1);
        $round!(12, 3, 0, 1, 2);
        $round!(16, 0, 1, 2, 3);
        $round!(20, 1, 2, 3, 0);
        $round!(24, 2, 3, 0, 1);
        $round!(28, 3, 0, 1, 2);
        $round!(32, 0, 1, 2, 3);
        $round!(36, 1, 2, 3, 0);
        $round!(40, 2, 3, 0, 1);
        $round!(44, 3, 0, 1, 2);
        $round!(48, 0, 1, 2, 3);
        $round!(52, 1, 2, 3, 0);
        $round!(56, 2, 3, 0, 1);
        $round!(60, 3, 0, 1, 2);
    };
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2")]
unsafe fn compress_hw(state: &mut [u32; 8], blocks: &[u8]) {
    use core::arch::aarch64::*;
    // SAFETY: the caller checked SHA2. Each load fits the state, a complete
    // 64-byte block or the four-word group of K selected by schedule!.
    unsafe {
        let mut abcd = vld1q_u32(state.as_ptr());
        let mut efgh = vld1q_u32(state.as_ptr().add(4));
        for block in blocks.chunks_exact(64) {
            let (abcd0, efgh0) = (abcd, efgh);
            let mut m: [_; 4] = core::array::from_fn(|i| {
                let v = vld1q_u8(block.as_ptr().add(16 * i));
                vreinterpretq_u32_u8(if cfg!(target_endian = "little") {
                    vrev32q_u8(v)
                } else {
                    v
                })
            });
            macro_rules! round {
                ($i:literal,$a:literal,$b:literal,$c:literal,$d:literal) => {{
                    let wk = vaddq_u32(m[$a], vld1q_u32(K.as_ptr().add($i)));
                    let prev = abcd;
                    abcd = vsha256hq_u32(abcd, efgh, wk);
                    efgh = vsha256h2q_u32(efgh, prev, wk);
                    if $i < 48 {
                        m[$a] = vsha256su1q_u32(vsha256su0q_u32(m[$a], m[$b]), m[$c], m[$d]);
                    }
                }};
            }
            schedule!(round);
            abcd = vaddq_u32(abcd, abcd0);
            efgh = vaddq_u32(efgh, efgh0);
        }
        vst1q_u32(state.as_mut_ptr(), abcd);
        vst1q_u32(state.as_mut_ptr().add(4), efgh);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "sha,ssse3,sse4.1")]
unsafe fn compress_hw(state: &mut [u32; 8], blocks: &[u8]) {
    use core::arch::x86_64::*;
    // SAFETY: the caller checked all three features. Unaligned loads and
    // stores stay within two halves of the state, four quarters of each
    // complete block, and groups of four round constants in K.
    unsafe {
        // SHA256RNDS2 takes ABEF and CDGH with A/C in the high lanes.
        let x = _mm_shuffle_epi32::<0xb1>(_mm_loadu_si128(state.as_ptr().cast()));
        let y = _mm_shuffle_epi32::<0x1b>(_mm_loadu_si128(state.as_ptr().add(4).cast()));
        let mut abef = _mm_alignr_epi8::<8>(x, y);
        let mut cdgh = _mm_blend_epi16::<0xf0>(y, x);
        let swap = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0b, 0x0405_0607_0001_0203);
        for (i, block) in blocks.chunks_exact(64).enumerate() {
            // Bring the next 2 KiB of a long sequential stream into cache.
            if let Some(next) = blocks.get((i + 32) * 64) {
                _mm_prefetch::<_MM_HINT_T0>((next as *const u8).cast());
            }
            let (abef0, cdgh0) = (abef, cdgh);
            let mut m: [_; 4] = core::array::from_fn(|i| {
                _mm_shuffle_epi8(_mm_loadu_si128(block.as_ptr().add(16 * i).cast()), swap)
            });
            macro_rules! round {
                ($i:literal,$a:literal,$b:literal,$c:literal,$d:literal) => {{
                    let wk = _mm_add_epi32(m[$a], _mm_loadu_si128(K.as_ptr().add($i).cast()));
                    cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
                    abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32::<0x0e>(wk));
                    if $i < 48 {
                        let t = _mm_sha256msg1_epu32(m[$a], m[$b]);
                        let w = _mm_alignr_epi8::<4>(m[$d], m[$c]);
                        m[$a] = _mm_sha256msg2_epu32(_mm_add_epi32(t, w), m[$d]);
                    }
                }};
            }
            schedule!(round);
            abef = _mm_add_epi32(abef, abef0);
            cdgh = _mm_add_epi32(cdgh, cdgh0);
        }
        let x = _mm_shuffle_epi32::<0x1b>(abef);
        let y = _mm_shuffle_epi32::<0xb1>(cdgh);
        _mm_storeu_si128(state.as_mut_ptr().cast(), _mm_blend_epi16::<0xf0>(x, y));
        _mm_storeu_si128(state.as_mut_ptr().add(4).cast(), _mm_alignr_epi8::<8>(y, x));
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
fn accelerated() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_x86_feature_detected!("sha")
            && std::arch::is_x86_feature_detected!("ssse3")
            && std::arch::is_x86_feature_detected!("sse4.1")
    }
    #[cfg(not(feature = "std"))]
    cfg!(all(
        target_feature = "sha",
        target_feature = "ssse3",
        target_feature = "sse4.1"
    ))
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn accelerated() -> bool {
    #[cfg(feature = "std")]
    {
        std::arch::is_aarch64_feature_detected!("sha2")
    }
    #[cfg(not(feature = "std"))]
    cfg!(target_feature = "sha2")
}

#[inline]
fn compress(state: &mut [u32; 8], blocks: &[u8]) {
    debug_assert_eq!(blocks.len() % 64, 0);
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "sse2")
    ))]
    if accelerated() {
        // SAFETY: checked all CPU features required by compress_hw.
        return unsafe { compress_hw(state, blocks) };
    }
    compress_soft(state, blocks);
}

/// Incremental SHA-256.
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    /// Start a new hash.
    pub const fn new() -> Self {
        Self {
            state: IV,
            buf: [0; 64],
            len: 0,
        }
    }

    /// Append input. Use fewer than 2^64 bits in total, per FIPS 180-4.
    #[inline]
    pub fn update(&mut self, mut data: &[u8]) -> &mut Self {
        let used = self.len as usize % 64;
        self.len = self.len.wrapping_add(data.len() as u64);
        if used != 0 {
            let n = (64 - used).min(data.len());
            self.buf[used..used + n].copy_from_slice(&data[..n]);
            if used + n < 64 {
                return self;
            }
            compress(&mut self.state, &self.buf);
            data = &data[n..];
        }
        let (blocks, tail) = data.split_at(data.len() / 64 * 64);
        if !blocks.is_empty() {
            compress(&mut self.state, blocks);
        }
        self.buf[..tail.len()].copy_from_slice(tail);
        self
    }

    /// Return the digest without consuming the running state.
    #[inline]
    pub fn finalize(&self) -> Digest {
        finish(self.state, &self.buf[..self.len as usize % 64], self.len)
    }
}

// Compress the last one or two blocks together. A short one-shot message
// fits here in its entirety, avoiding a second dispatch and state shuffle.
#[inline]
fn finish(mut state: [u32; 8], tail: &[u8], len: u64) -> Digest {
    debug_assert!(tail.len() < 120);
    let mut pad = [0; 128];
    let end = if tail.len() < 56 { 64 } else { 128 };
    pad[..tail.len()].copy_from_slice(tail);
    pad[tail.len()] = 0x80;
    pad[end - 8..end].copy_from_slice(&len.wrapping_mul(8).to_be_bytes());
    compress(&mut state, &pad[..end]);
    let mut digest = [0; 32];
    for (bytes, word) in digest.chunks_exact_mut(4).zip(state) {
        bytes.copy_from_slice(&word.to_be_bytes());
    }
    Digest(digest)
}

/// Compute SHA-256 over a byte slice.
#[inline]
pub fn sha256(data: &[u8]) -> Digest {
    let mut state = IV;
    let mut tail = data;
    if data.len() >= 120 {
        let n = data.len() / 64 * 64;
        compress(&mut state, &data[..n]);
        tail = &data[n..];
    }
    finish(state, tail, data.len() as u64)
}

/// Streaming HMAC-SHA256. Cloning the state reuses the keyed prefix.
#[derive(Clone)]
pub struct HmacSha256 {
    inner: Sha256,
    outer: Sha256,
}

impl HmacSha256 {
    /// Start a MAC. Keys longer than one block are hashed first.
    pub fn new(key: &[u8]) -> Self {
        let mut pad = [0u8; 64];
        if key.len() > 64 {
            pad[..32].copy_from_slice(sha256(key).as_bytes());
        } else {
            pad[..key.len()].copy_from_slice(key);
        }
        let mut inner = Sha256::new();
        let mut outer = Sha256::new();
        for b in &mut pad {
            *b ^= 0x36;
        }
        inner.update(&pad);
        for b in &mut pad {
            *b ^= 0x36 ^ 0x5c;
        }
        outer.update(&pad);
        Self { inner, outer }
    }

    /// Append message bytes.
    pub fn update(&mut self, data: &[u8]) -> &mut Self {
        self.inner.update(data);
        self
    }

    /// Compute the full 32-byte tag without consuming the running state.
    pub fn finalize(&self) -> Digest {
        self.outer
            .clone()
            .update(self.inner.finalize().as_bytes())
            .finalize()
    }
}

/// Compute a full HMAC-SHA256 authentication tag.
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> Digest {
    HmacSha256::new(key).update(data).finalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_matches_dispatch_on_unaligned_blocks() {
        let input: [u8; 64 * 129 + 1] = core::array::from_fn(|i| (i * 47 + i / 37) as u8);
        for n in [1, 2, 3, 16, 129] {
            let data = &input[1..=64 * n];
            let mut soft = IV;
            let mut dispatched = IV;
            compress_soft(&mut soft, data);
            compress(&mut dispatched, data);
            assert_eq!(soft, dispatched);
        }
    }
}
