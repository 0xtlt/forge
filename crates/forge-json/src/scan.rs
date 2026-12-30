//! Find string boundaries without reading before or beyond the slice.
//! The same scanner serves unescaping, skipping, and output escaping.

#[inline(always)]
pub fn string_boundary(bytes: &[u8]) -> usize {
    boundary::<false>(bytes)
}

#[inline(always)]
pub(crate) fn ascii_boundary(bytes: &[u8]) -> usize {
    boundary::<true>(bytes)
}

#[inline(always)]
fn boundary<const ASCII: bool>(bytes: &[u8]) -> usize {
    // Scalar targets pass the full slice directly to the word scanner.
    #[allow(unused_mut, reason = "only enabled SIMD loops consume blocks here")]
    let mut rest = bytes;
    #[cfg(all(
        not(feature = "portable"),
        target_arch = "x86_64",
        target_feature = "avx2"
    ))]
    while let Some(block) = rest.first_chunk::<32>() {
        use std::arch::x86_64::*;
        // SAFETY: the target has AVX2 and the array proves the unaligned load fits.
        let mask = unsafe {
            let x = _mm256_loadu_si256(block.as_ptr().cast());
            let quotes = _mm256_cmpeq_epi8(x, _mm256_set1_epi8(b'"' as i8));
            let slash = _mm256_cmpeq_epi8(x, _mm256_set1_epi8(b'\\' as i8));
            let low = if ASCII {
                _mm256_cmpgt_epi8(_mm256_set1_epi8(32), x)
            } else {
                _mm256_cmpeq_epi8(_mm256_min_epu8(x, _mm256_set1_epi8(31)), x)
            };
            _mm256_movemask_epi8(_mm256_or_si256(low, _mm256_or_si256(quotes, slash))) as u32
        };
        if mask != 0 {
            return bytes.len() - rest.len() + mask.trailing_zeros() as usize;
        }
        rest = &rest[32..];
    }
    #[cfg(all(
        not(feature = "portable"),
        target_arch = "x86_64",
        target_feature = "sse2"
    ))]
    while let Some(block) = rest.first_chunk::<16>() {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is a target feature. The array proves all 16 bytes are readable.
        let mask = unsafe {
            let x = _mm_loadu_si128(block.as_ptr().cast());
            let quotes = _mm_cmpeq_epi8(x, _mm_set1_epi8(b'"' as i8));
            let slash = _mm_cmpeq_epi8(x, _mm_set1_epi8(b'\\' as i8));
            let low = if ASCII {
                _mm_cmpgt_epi8(_mm_set1_epi8(32), x)
            } else {
                _mm_cmpeq_epi8(_mm_min_epu8(x, _mm_set1_epi8(31)), x)
            };
            _mm_movemask_epi8(_mm_or_si128(low, _mm_or_si128(quotes, slash))) as u32
        };
        if mask != 0 {
            return bytes.len() - rest.len() + mask.trailing_zeros() as usize;
        }
        rest = &rest[16..];
    }
    #[cfg(all(
        not(feature = "portable"),
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    while let Some(block) = rest.first_chunk::<16>() {
        use std::arch::aarch64::*;
        // SAFETY: NEON is enabled and vld1q_u8 reads exactly the array.
        // Narrowing leaves four bits per input byte, low addresses first.
        let mask = unsafe {
            let x = vld1q_u8(block.as_ptr());
            let marks = vorrq_u8(
                vceqq_u8(x, vdupq_n_u8(b'"')),
                vceqq_u8(x, vdupq_n_u8(b'\\')),
            );
            let low = if ASCII {
                vcltq_s8(vreinterpretq_s8_u8(x), vdupq_n_s8(32))
            } else {
                vcltq_u8(x, vdupq_n_u8(32))
            };
            let hit = vorrq_u8(marks, low);
            vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(
                hit,
            ))))
        };
        if mask != 0 {
            return bytes.len() - rest.len() + mask.trailing_zeros() as usize / 4;
        }
        rest = &rest[16..];
    }
    bytes.len() - rest.len()
        + if ASCII {
            tail(rest)
        } else {
            swar::<false>(rest)
        }
}

#[inline(never)]
fn tail(bytes: &[u8]) -> usize {
    swar::<true>(bytes)
}

#[inline(always)]
fn word_mask<const ASCII: bool>(block: &[u8; 8]) -> u64 {
    const ONE: u64 = 0x0101_0101_0101_0101;
    let word = u64::from_le_bytes(*block);
    // Borrow between lanes can set later bits, never the first matching bit.
    let less = |x: u64, n: u64| x.wrapping_sub(n * ONE) & !x;
    (if ASCII { word } else { 0 }
        | less(word, 32)
        | less(word ^ (ONE * 34), 1)
        | less(word ^ (ONE * 92), 1))
        & (ONE * 128)
}

/// Only the writer knows the exact length up front. Cover short strings
/// with two or three overlapping words, without reading beyond either end.
/// On a hit, the ordinary scanner finds the first byte to escape.
#[inline(always)]
pub(crate) fn encode_boundary(bytes: &[u8]) -> usize {
    if (8..=24).contains(&bytes.len()) {
        let edges = word_mask::<false>(bytes.first_chunk().unwrap())
            | word_mask::<false>(bytes.last_chunk().unwrap());
        let mid = if bytes.len() > 16 {
            word_mask::<false>(bytes[8..].first_chunk().unwrap())
        } else {
            0
        };
        if edges | mid == 0 {
            return bytes.len();
        }
    }
    string_boundary(bytes)
}

#[inline]
fn swar<const ASCII: bool>(mut bytes: &[u8]) -> usize {
    let len = bytes.len();
    while let Some(block) = bytes.first_chunk::<8>() {
        let mask = word_mask::<ASCII>(block);
        if mask != 0 {
            return len - bytes.len() + mask.trailing_zeros() as usize / 8;
        }
        bytes = &bytes[8..];
    }
    len - bytes.len()
        + bytes
            .iter()
            .position(|&b| (ASCII && b > 127) || b < 32 || b == b'"' || b == b'\\')
            .unwrap_or(bytes.len())
}

#[inline(never)]
pub(crate) fn whitespace(bytes: &[u8]) -> usize {
    let mut n = 0;
    while let Some(b' ' | b'\r' | b'\n' | b'\t') = bytes.get(n) {
        n += 1;
        if bytes[n..].starts_with(b"        ") {
            n += 8;
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    fn scalar(x: &[u8]) -> usize {
        x.iter()
            .position(|&b| b < 32 || b == 34 || b == 92)
            .unwrap_or(x.len())
    }
    #[test]
    fn every_lane_and_byte() {
        let mut buf = [b'a'; 128];
        for i in 0..=65 {
            for b in 0..=255 {
                buf[i] = b;
                let input = &buf[..(i + 32).min(buf.len())];
                let expected = scalar(input);
                assert_eq!(swar::<false>(input), expected, "{i} {b}");
                assert_eq!(string_boundary(input), expected, "{i} {b}");
                let ascii = if b >= 128 { i } else { expected };
                assert_eq!(swar::<true>(input), ascii, "{i} {b}");
                assert_eq!(ascii_boundary(input), ascii, "{i} {b}");
            }
            buf[i] = b'a';
        }
    }
    #[test]
    fn short_output_covers_every_byte_without_padding() {
        for len in 0..=26 {
            let mut buf = vec![b'a'; len];
            assert_eq!(encode_boundary(&buf), len);
            for i in 0..len {
                for b in [0, 9, 31, 32, 34, 92, 127, 128, 255] {
                    buf[i] = b;
                    assert_eq!(encode_boundary(&buf), scalar(&buf), "{len} {i} {b}");
                }
                buf[i] = b'a';
            }
        }
        let text = "éè🚀".as_bytes();
        assert_eq!(encode_boundary(text), text.len());
    }

    #[test]
    fn unaligned_tails() {
        let mut buf = [b' '; 131];
        for start in 0..32 {
            for n in 0..=96 {
                buf[start + n] = b'\\';
                assert_eq!(string_boundary(&buf[start..start + n]), n);
                assert_eq!(string_boundary(&buf[start..]), n);
                assert_eq!(ascii_boundary(&buf[start..start + n]), n);
                assert_eq!(ascii_boundary(&buf[start..]), n);
                assert_eq!(whitespace(&buf[start..]), n);
                buf[start + n] = b' ';
            }
        }
        assert_eq!(whitespace(b"\r \n\t  \x0b"), 6);
    }
}
