use super::{Block, Cv, IV};

// Generate the seven message orders directly from BLAKE3's permutation.
const ORDER: [[usize; 16]; 7] = {
    let perm = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
    let mut orders = [[0; 16]; 7];
    orders[0] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let mut r = 1;
    while r < 7 {
        let mut i = 0;
        while i < 16 {
            orders[r][i] = orders[r - 1][perm[i]];
            i += 1;
        }
        r += 1;
    }
    orders
};

// Used for both a single scalar state and multiple independent vector
// lanes. Each round is four column mixes, then four diagonal mixes.
macro_rules! round {
    ($g:ident, $s:expr) => {{
        let s = $s;
        $g!(0, 4, 8, 12, s[0], s[1]);
        $g!(1, 5, 9, 13, s[2], s[3]);
        $g!(2, 6, 10, 14, s[4], s[5]);
        $g!(3, 7, 11, 15, s[6], s[7]);
        $g!(0, 5, 10, 15, s[8], s[9]);
        $g!(1, 6, 11, 12, s[10], s[11]);
        $g!(2, 7, 8, 13, s[12], s[13]);
        $g!(3, 4, 9, 14, s[14], s[15]);
    }};
}

fn portable(cv: &Cv, m: &Block, counter: u64, len: u32, flags: u32) -> Block {
    let mut v = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        counter as u32,
        (counter >> 32) as u32,
        len,
        flags,
    ];
    macro_rules! g {
        ($a:literal,$b:literal,$c:literal,$d:literal,$x:expr,$y:expr) => {{
            v[$a] = v[$a].wrapping_add(v[$b]).wrapping_add(m[$x]);
            v[$d] = (v[$d] ^ v[$a]).rotate_right(16);
            v[$c] = v[$c].wrapping_add(v[$d]);
            v[$b] = (v[$b] ^ v[$c]).rotate_right(12);
            v[$a] = v[$a].wrapping_add(v[$b]).wrapping_add(m[$y]);
            v[$d] = (v[$d] ^ v[$a]).rotate_right(8);
            v[$c] = v[$c].wrapping_add(v[$d]);
            v[$b] = (v[$b] ^ v[$c]).rotate_right(7);
        }};
    }
    for order in &ORDER {
        round!(g, order);
    }
    for i in 0..8 {
        v[i] ^= v[i + 8];
        v[i + 8] ^= cv[i];
    }
    v
}

// Some bare-metal x86-64 targets disable vector registers entirely.
// Do not compile the SIMD backends for those ABIs, even as dead code.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little")
))]
use super::{CHUNK, CHUNK_END, CHUNK_START};

// One vector per state word, one independent chunk per lane. Transpose
// the input at each 64-byte block and the CVs only once at the end.
// The operation arguments are intrinsics in the target-feature function.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little")
))]
macro_rules! hash_lanes {
    ($key:expr, $flags:expr, $lo:expr, $hi:expr, $load:expr,
     $splat:expr, $add:expr, $xor:expr, $r16:expr, $r12:expr, $r8:expr, $r7:expr) => {{
        let splat = $splat;
        let mut cv = $key.map(splat);
        for block_index in 0..16 {
            let flags = $flags
                | match block_index {
                    0 => CHUNK_START,
                    15 => CHUNK_END,
                    _ => 0,
                };
            let m = $load(block_index);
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
                $lo,
                $hi,
                splat(64),
                splat(flags),
            ];
            macro_rules! g {
                ($a:literal,$b:literal,$c:literal,$d:literal,$x:expr,$y:expr) => {{
                    v[$a] = $add($add(v[$a], m[$x]), v[$b]);
                    v[$d] = $r16($xor(v[$d], v[$a]));
                    v[$c] = $add(v[$c], v[$d]);
                    v[$b] = $r12($xor(v[$b], v[$c]));
                    v[$a] = $add($add(v[$a], m[$y]), v[$b]);
                    v[$d] = $r8($xor(v[$d], v[$a]));
                    v[$c] = $add(v[$c], v[$d]);
                    v[$b] = $r7($xor(v[$b], v[$c]));
                }};
            }
            // Constant message indices allow direct register/stack operands.
            round!(g, ORDER[0]);
            round!(g, ORDER[1]);
            round!(g, ORDER[2]);
            round!(g, ORDER[3]);
            round!(g, ORDER[4]);
            round!(g, ORDER[5]);
            round!(g, ORDER[6]);
            cv = core::array::from_fn(|i| $xor(v[i], v[i + 8]));
        }
        cv
    }};
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod avx2;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod x86;

#[derive(Clone, Copy)]
enum Kind {
    Portable,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Sse41,
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    Avx2,
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    Neon,
}

// Keep the constructor private to this module. Only feature detection may
// select a backend that needs target-specific instructions.
#[derive(Clone, Copy)]
pub(super) struct Backend(Kind);

impl Backend {
    #[inline]
    pub(super) fn detect() -> Self {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            #[cfg(feature = "std")]
            let (sse, avx2) = (
                std::arch::is_x86_feature_detected!("ssse3")
                    && std::arch::is_x86_feature_detected!("sse4.1"),
                std::arch::is_x86_feature_detected!("avx2"),
            );
            #[cfg(not(feature = "std"))]
            let (sse, avx2) = (
                cfg!(all(target_feature = "ssse3", target_feature = "sse4.1")),
                cfg!(target_feature = "avx2"),
            );
            if sse {
                return Self(if avx2 { Kind::Avx2 } else { Kind::Sse41 });
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        {
            #[cfg(feature = "std")]
            let neon = std::arch::is_aarch64_feature_detected!("neon");
            #[cfg(not(feature = "std"))]
            let neon = cfg!(target_feature = "neon");
            if neon {
                return Self(Kind::Neon);
            }
        }
        Self(Kind::Portable)
    }

    #[inline]
    pub(super) fn compress(self, cv: &Cv, m: &Block, counter: u64, len: u32, flags: u32) -> Block {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if matches!(self.0, Kind::Sse41 | Kind::Avx2) {
            // SAFETY: detect checked SSSE3 and SSE4.1 for both x86 variants.
            return unsafe { x86::compress(cv, m, counter, len, flags) };
        }
        portable(cv, m, counter, len, flags)
    }

    // Return the number of CVs written and the number of chunks in each.
    // A zero lane count asks the caller to handle a single chunk instead.
    #[inline]
    pub(super) fn chunks(
        self,
        key: &Cv,
        flags: u32,
        counter: u64,
        input: &[u8],
        out: &mut [Cv; 8],
    ) -> (usize, usize) {
        match self.0 {
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Kind::Avx2 if input.len() >= 8 * CHUNK => {
                // Reduce aligned, power-of-two subtrees in parallel too.
                // Cap recursion at five levels to bound temporary storage.
                let groups = input.len() / (8 * CHUNK);
                let width = 1 << groups.ilog2().min(counter.trailing_zeros()).min(5);
                let (batch, ahead) = input.split_at(8 * width * CHUNK);
                // SAFETY: detect checked AVX2. The batch is 8 * 2^k full chunks.
                *out = unsafe { avx2::subtree(key, flags, counter, batch, ahead) };
                (8, width)
            }
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Kind::Sse41 | Kind::Avx2 if input.len() >= 4 * CHUNK => {
                // SAFETY: detect checked SSSE3 and SSE4.1. Four chunks fit.
                out[..4].copy_from_slice(&unsafe {
                    x86::hash4(key, flags, counter, input[..4 * CHUNK].try_into().unwrap())
                });
                (4, 1)
            }
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            Kind::Neon if input.len() >= 4 * CHUNK => {
                // SAFETY: detect checked NEON, and all four chunks fit.
                out[..4].copy_from_slice(&unsafe {
                    neon::hash4(key, flags, counter, input[..4 * CHUNK].try_into().unwrap())
                });
                (4, 1)
            }
            _ => {
                let _ = (key, flags, counter, input, out);
                (0, 0)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blake3::{
        chunk_output, Blake3, CHUNK, DERIVE_KEY_CONTEXT, DERIVE_KEY_MATERIAL, KEYED_HASH,
    };

    #[test]
    fn lanes_match_scalar_across_counter_carry() {
        let data: [u8; 8 * CHUNK + 1] = core::array::from_fn(|i| (i % 251) as u8);
        let backend = Backend::detect();
        let portable = Backend(Kind::Portable);
        let key = [0x12345678, 4, 93, 1, 0x22113355, 37, 17, 91];
        for n in [4, 8] {
            for flags in [0, KEYED_HASH, DERIVE_KEY_CONTEXT, DERIVE_KEY_MATERIAL] {
                for base in [0, 100, u32::MAX as u64 - 2, 1 << 40] {
                    let input = &data[1..=n * CHUNK];
                    let mut cvs = [[0; 8]; 8];
                    let (count, _) = backend.chunks(&key, flags, base, input, &mut cvs);
                    let expected = match backend.0 {
                        Kind::Portable => 0,
                        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                        Kind::Avx2 => n,
                        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                        Kind::Sse41 => 4,
                        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                        Kind::Neon => 4,
                    };
                    assert_eq!(count, expected);
                    for (i, cv) in cvs[..count].iter().enumerate() {
                        let chunk = &input[i * CHUNK..(i + 1) * CHUNK];
                        let output = chunk_output(portable, key, flags, base + i as u64, chunk);
                        assert_eq!(*cv, output.chaining_value(portable));
                    }
                }
            }
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn full_subtree_and_continuation_match_scalar() {
        // Exercise all five levels of batched AVX2 parent nodes, an
        // unaligned start and a second subtree after finalization.
        let data: Vec<u8> = (0..=512 * CHUNK + 1).map(|i| (i % 251) as u8).collect();
        let mut soft = Blake3::start(IV, 0, Backend(Kind::Portable));
        let mut simd = Blake3::new();
        for piece in data[1..].chunks(256 * CHUNK) {
            soft.update(piece);
            simd.update(piece);
            assert_eq!(soft.finalize(), simd.finalize());
        }
    }

    #[test]
    fn streaming_tree_matches_scalar_in_every_domain() {
        let mut data = [0u8; 33 * CHUNK + 7];
        for (i, x) in data.iter_mut().enumerate() {
            *x = (i.wrapping_mul(1234567) >> 12) as u8;
        }
        for flags in [0, KEYED_HASH, DERIVE_KEY_CONTEXT, DERIVE_KEY_MATERIAL] {
            for n in [
                0,
                1,
                64,
                1024,
                4095,
                4096,
                4097,
                8192,
                8193,
                16384,
                data.len(),
            ] {
                let mut soft = Blake3::start(IV, flags, Backend(Kind::Portable));
                let mut simd = Blake3::start(IV, flags, Backend::detect());
                soft.update(&data[..n]);
                for chunk in data[..n].chunks(9123) {
                    simd.update(chunk);
                }
                let mut a = [0; 259];
                let mut b = [0; 259];
                soft.finalize_xof(&mut a);
                simd.finalize_xof(&mut b);
                assert_eq!(a, b, "len {n}, flags {flags}");
            }
        }
    }
}
