//! Search for any of one to three bytes, or two bytes at a fixed distance.
//! N = 0 is the latter case. All loads remain inside the input slice.

#[inline]
pub(crate) fn memchr(bytes: &[u8], a: u8) -> Option<usize> {
    scan::<1>(bytes, [a, 0, 0], 0)
}
#[inline]
pub(crate) fn memchr2(bytes: &[u8], a: u8, b: u8) -> Option<usize> {
    scan::<2>(bytes, [a, b, 0], 0)
}
#[inline]
pub(crate) fn memchr3(bytes: &[u8], a: u8, b: u8, c: u8) -> Option<usize> {
    scan::<3>(bytes, [a, b, c], 0)
}

pub(crate) struct Substring {
    pub text: String,
    distance: usize,
}

impl Substring {
    pub fn new(text: String) -> Self {
        // Choose the second byte once per pattern. Prefer a different
        // byte, then one less common in plain text. Ties favor distance.
        let n = text.as_bytes();
        let distance = (1..n.len().min(64))
            .max_by_key(|&i| match n[i] {
                b if b == n[0] => 0,
                b if b.is_ascii_whitespace() => 1,
                b if b"etaoinshrdl".contains(&b) => 2,
                _ => 3,
            })
            .unwrap_or(0);
        Self { text, distance }
    }

    pub fn find(&self, hay: &str) -> Option<usize> {
        let needle = self.text.as_str();
        let n = needle.as_bytes();
        match n.len() {
            0 => return Some(0),
            1 => return memchr(hay.as_bytes(), n[0]),
            // Keep candidate verification bounded. Rust's str search uses a
            // linear two-way search even on periodic needles.
            65.. => return hay.find(needle),
            _ => {}
        }
        let distance = self.distance;
        let bytes = hay.as_bytes();
        let mut at = 0;
        while bytes.len() - at >= n.len() {
            at += scan::<0>(&bytes[at..], [n[0], n[distance], 0], distance)?;
            if bytes[at..].starts_with(n) {
                return Some(at);
            }
            at += 1;
        }
        None
    }
}

#[inline]
fn scan<const N: usize>(bytes: &[u8], keys: [u8; 3], distance: usize) -> Option<usize> {
    debug_assert!(distance <= bytes.len());
    #[cfg(target_arch = "x86_64")]
    if bytes.len() - distance >= 16 {
        if bytes.len() - distance >= 32 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: tested at runtime, including OS support for YMM state.
            return unsafe { avx2::<N>(bytes, keys, distance) };
        }
        // SAFETY: SSE2 is in the x86-64 baseline.
        return unsafe { sse2::<N>(bytes, keys, distance) };
    }
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if bytes.len() - distance >= 16 {
        // SAFETY: enabled in the target specification.
        return unsafe { neon::<N>(bytes, keys, distance) };
    }
    scalar::<N>(bytes, keys, distance, 0)
}

#[inline]
fn scalar<const N: usize>(
    bytes: &[u8],
    [a, b, c]: [u8; 3],
    distance: usize,
    at: usize,
) -> Option<usize> {
    (at..bytes.len() - distance).find(|&i| {
        let v = bytes[i];
        if N == 0 {
            v == a && bytes[i + distance] == b
        } else {
            v == a || (N >= 2 && v == b) || (N == 3 && v == c)
        }
    })
}

#[cfg(target_arch = "x86_64")]
macro_rules! x86_scan {
    ($name:ident, $feature:literal, $width:literal, $load:ident, $splat:ident, $eq:ident,
     $or:ident, $and:ident, $mask:ident) => {
        #[target_feature(enable = $feature)]
        unsafe fn $name<const N: usize>(
            bytes: &[u8],
            keys: [u8; 3],
            distance: usize,
        ) -> Option<usize> {
            use std::arch::x86_64::*;
            let mut at = 0;
            while bytes.len() - distance - at >= $width {
                // SAFETY: the loop proves that both unaligned vectors fit.
                // The caller has checked the required CPU features.
                let mask = unsafe {
                    let p = bytes.as_ptr().add(at);
                    let x = $load(p.cast());
                    let mut hits = $eq(x, $splat(keys[0] as i8));
                    if N == 0 {
                        let y = $load(p.add(distance).cast());
                        hits = $and(hits, $eq(y, $splat(keys[1] as i8)));
                    } else if N >= 2 {
                        hits = $or(hits, $eq(x, $splat(keys[1] as i8)));
                        if N == 3 {
                            hits = $or(hits, $eq(x, $splat(keys[2] as i8)));
                        }
                    }
                    $mask(hits) as u32
                };
                if mask != 0 {
                    return Some(at + mask.trailing_zeros() as usize);
                }
                at += $width;
            }
            scalar::<N>(bytes, keys, distance, at)
        }
    };
}

#[cfg(target_arch = "x86_64")]
x86_scan!(
    sse2,
    "sse2",
    16,
    _mm_loadu_si128,
    _mm_set1_epi8,
    _mm_cmpeq_epi8,
    _mm_or_si128,
    _mm_and_si128,
    _mm_movemask_epi8
);
#[cfg(target_arch = "x86_64")]
x86_scan!(
    avx2,
    "avx2",
    32,
    _mm256_loadu_si256,
    _mm256_set1_epi8,
    _mm256_cmpeq_epi8,
    _mm256_or_si256,
    _mm256_and_si256,
    _mm256_movemask_epi8
);

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[target_feature(enable = "neon")]
unsafe fn neon<const N: usize>(bytes: &[u8], keys: [u8; 3], distance: usize) -> Option<usize> {
    use std::arch::aarch64::*;
    let mut at = 0;
    while bytes.len() - distance - at >= 16 {
        // SAFETY: the loop bounds both unaligned loads. Narrowing pairs of
        // lanes leaves four mask bits per byte, low addresses first.
        let mask = unsafe {
            let p = bytes.as_ptr().add(at);
            let x = vld1q_u8(p);
            let mut hits = vceqq_u8(x, vdupq_n_u8(keys[0]));
            if N == 0 {
                let y = vld1q_u8(p.add(distance));
                hits = vandq_u8(hits, vceqq_u8(y, vdupq_n_u8(keys[1])));
            } else if N >= 2 {
                hits = vorrq_u8(hits, vceqq_u8(x, vdupq_n_u8(keys[1])));
                if N == 3 {
                    hits = vorrq_u8(hits, vceqq_u8(x, vdupq_n_u8(keys[2])));
                }
            }
            vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(
                hits,
            ))))
        };
        if mask != 0 {
            return Some(at + mask.trailing_zeros() as usize / 4);
        }
        at += 16;
    }
    scalar::<N>(bytes, keys, distance, at)
}

/// One bit per group of alternatives for each nibble of the first three
/// bytes. A nonzero intersection is only a candidate, verified by the caller.
/// Sharing a bit can introduce false positives but cannot hide a literal.
pub(crate) struct Prefixes {
    masks: [[[u8; 16]; 2]; 3],
}

impl Prefixes {
    pub fn new(words: &[String]) -> Option<Self> {
        if words.iter().any(|w| w.len() < 2) {
            return None;
        }
        let mut masks = [[[0; 16]; 2]; 3];
        for (i, s) in words.iter().enumerate() {
            let bit = 1 << (i % 8);
            for (j, pair) in masks.iter_mut().enumerate() {
                if let Some(&b) = s.as_bytes().get(j) {
                    pair[0][usize::from(b & 15)] |= bit;
                    pair[1][usize::from(b >> 4)] |= bit;
                } else {
                    for byte in pair.iter_mut().flatten() {
                        *byte |= bit;
                    }
                }
            }
        }
        Some(Self { masks })
    }

    /// Return the number of positions known not to match. The caller also
    /// checks the short tail, including a possible final two-byte word.
    #[inline]
    pub fn skip(&self, bytes: &[u8]) -> usize {
        #[cfg(target_arch = "x86_64")]
        if bytes.len() >= 34 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: tested at runtime.
            return unsafe { self.avx2(bytes) };
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        if bytes.len() >= 18 {
            // SAFETY: NEON is enabled by the target.
            return unsafe { self.neon(bytes) };
        }
        // Other targets and short tails can use the first-byte dispatch.
        let _ = (&self.masks, bytes);
        0
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn avx2(&self, bytes: &[u8]) -> usize {
        use std::arch::x86_64::*;
        let mut at = 0;
        while bytes.len() - at >= 34 {
            // SAFETY: 32 lanes plus two bytes of lookahead fit. Each
            // lookup table is exactly 16 bytes, duplicated into both lanes.
            let mask = unsafe {
                let mut hits = _mm256_set1_epi8(-1);
                for (j, [low, high]) in self.masks.iter().enumerate() {
                    let x = _mm256_loadu_si256(bytes.as_ptr().add(at + j).cast());
                    let lo = _mm256_and_si256(x, _mm256_set1_epi8(15));
                    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(x), _mm256_set1_epi8(15));
                    let a = _mm256_broadcastsi128_si256(_mm_loadu_si128(low.as_ptr().cast()));
                    let b = _mm256_broadcastsi128_si256(_mm_loadu_si128(high.as_ptr().cast()));
                    let same =
                        _mm256_and_si256(_mm256_shuffle_epi8(a, lo), _mm256_shuffle_epi8(b, hi));
                    hits = _mm256_and_si256(hits, same);
                }
                !_mm256_movemask_epi8(_mm256_cmpeq_epi8(hits, _mm256_setzero_si256())) as u32
            };
            if mask != 0 {
                return at + mask.trailing_zeros() as usize;
            }
            at += 32;
        }
        at
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    #[target_feature(enable = "neon")]
    unsafe fn neon(&self, bytes: &[u8]) -> usize {
        use std::arch::aarch64::*;
        let mut at = 0;
        while bytes.len() - at >= 18 {
            // SAFETY: 16 lanes plus two bytes fit, as do the 16-byte tables.
            let mask = unsafe {
                let mut hits = vdupq_n_u8(255);
                for (j, [low, high]) in self.masks.iter().enumerate() {
                    let x = vld1q_u8(bytes.as_ptr().add(at + j));
                    let lo = vandq_u8(x, vdupq_n_u8(15));
                    let hi = vshrq_n_u8::<4>(x);
                    let a = vqtbl1q_u8(vld1q_u8(low.as_ptr()), lo);
                    let b = vqtbl1q_u8(vld1q_u8(high.as_ptr()), hi);
                    hits = vandq_u8(hits, vandq_u8(a, b));
                }
                let bits = vcgtq_u8(hits, vdupq_n_u8(0));
                vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(
                    bits,
                ))))
            };
            if mask != 0 {
                return at + mask.trailing_zeros() as usize / 4;
            }
            at += 16;
        }
        at
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check<const N: usize>(bytes: &[u8], distance: usize) {
        let keys = [0x80, 2, 0xff];
        let expected = scalar::<N>(bytes, keys, distance, 0);
        assert_eq!(scan::<N>(bytes, keys, distance), expected);
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 is baseline, AVX2 is checked before calling.
        unsafe {
            assert_eq!(sse2::<N>(bytes, keys, distance), expected);
            if std::is_x86_feature_detected!("avx2") {
                assert_eq!(avx2::<N>(bytes, keys, distance), expected);
            }
        }
    }

    #[test]
    fn every_alignment_and_tail() {
        let mut bytes = [0u8; 224];
        for i in [31, 33, 64, 123, 199] {
            bytes[i] = 0x80;
            bytes[i + 3] = 2;
            bytes[i + 9] = 0xff;
        }
        for start in 0..bytes.len() {
            for end in start..=bytes.len() {
                let slice = &bytes[start..end];
                check::<1>(slice, 0);
                check::<2>(slice, 0);
                check::<3>(slice, 0);
                if slice.len() >= 3 {
                    check::<0>(slice, 3);
                }
            }
        }
    }

    #[test]
    fn substring_candidates() {
        let repeated = (0..130).map(|len| "a".repeat(len));
        let mixed = ["pub fn ", "aba ", "the", "a-a", "λ", "é🦀中", "🦀abc🦀"];
        for needle in repeated.chain(mixed.map(str::to_owned)) {
            let search = Substring::new(needle.clone());
            for text in [
                "a".repeat(80),
                format!("ab{}z", "a".repeat(70)),
                "ba".repeat(100),
                format!("{}abc{needle}", "abcdabc".repeat(13)),
                format!("{}xyz{needle}λ", "éλ".repeat(34)),
            ] {
                assert_eq!(search.find(&text), text.find(&needle));
            }
        }
    }
}
