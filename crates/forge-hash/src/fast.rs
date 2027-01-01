//! A multiply-fold hash in the style of wyhash. All byte loads are little
//! endian. Four independent accumulators hide multiply latency on long keys.
use core::hash::{BuildHasher, Hasher};

const P0: u64 = 0xa076_1d64_78bd_642f;
const P1: u64 = 0xe703_7ed1_a0b4_28db;
const P2: u64 = 0x8ebc_6af0_9c88_c6e3;
const P3: u64 = 0x5899_65cc_7537_4cc3;

#[inline(always)]
fn fold(a: u64, b: u64) -> u64 {
    let product = (a as u128) * (b as u128);
    product as u64 ^ (product >> 64) as u64
}

#[inline(always)]
fn word(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}

#[inline(always)]
fn mix(x: u64, y: u64) -> u64 {
    // Retain both inputs when either multiplicand happens to be zero.
    fold(x, y) ^ x ^ y.rotate_left(32)
}

#[inline(always)]
fn pair(bytes: &[u8], state: u64, salt: u64) -> u64 {
    mix(word(bytes) ^ salt, word(&bytes[8..]) ^ state)
}

#[inline]
fn long(mut bytes: &[u8], mut seed: u64) -> (u64, u64, u64) {
    // Reserve the final 16 bytes, overlapping the previous pair if needed.
    let tail = &bytes[bytes.len() - 16..];
    if bytes.len() > 64 {
        let (mut b, mut c, mut d) = (seed ^ P1, seed ^ P2, seed ^ P3);
        while bytes.len() > 64 {
            seed = pair(bytes, seed, P0);
            b = pair(&bytes[16..], b, P1);
            c = pair(&bytes[32..], c, P2);
            d = pair(&bytes[48..], d, P3);
            bytes = &bytes[64..];
        }
        seed ^= b ^ c ^ d;
    }
    while bytes.len() > 16 {
        seed = pair(bytes, seed, P2);
        bytes = &bytes[16..];
    }
    (word(tail), word(&tail[8..]), seed)
}

/// Hash a byte slice with a fixed seed of zero. For trusted inputs only.
#[inline]
pub fn fast_hash(bytes: &[u8]) -> u64 {
    fast_hash_seeded(bytes, 0)
}

/// Hash a byte slice with an explicit seed. Results may change across releases.
#[inline]
pub fn fast_hash_seeded(bytes: &[u8], seed: u64) -> u64 {
    let len = bytes.len();
    let seed = seed ^ P0;
    let (a, b, state) = if len > 16 {
        long(bytes, seed)
    } else if len >= 8 {
        (word(bytes), word(&bytes[len - 8..]), seed)
    } else if len >= 4 {
        let head = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        let tail = u32::from_le_bytes(bytes[len - 4..].try_into().unwrap());
        (head as u64, tail as u64, seed)
    } else if len != 0 {
        let x = (bytes[0] as u64) << 16 | (bytes[len / 2] as u64) << 8 | bytes[len - 1] as u64;
        (x, 0, seed)
    } else {
        (0, 0, seed)
    };
    fold(P2 ^ len as u64, mix(a ^ P1, b ^ state) ^ P3)
}

/// A fast, non-cryptographic hasher for trusted table keys.
///
/// Each write mixes one field. As permitted by [`Hasher`], splitting a
/// byte slice across writes can change the result.
#[derive(Clone, Default)]
pub struct FastHasher(u64);

impl FastHasher {
    /// Start with seed zero.
    pub const fn new() -> Self {
        Self(0)
    }

    /// Start with a chosen seed.
    pub const fn with_seed(seed: u64) -> Self {
        Self(seed)
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.0 = fast_hash_seeded(bytes, self.0);
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        // Two folds diffuse high bits into the initial bucket. Reuse
        // the second multiplier as a salt so a zero word also mixes.
        self.0 = fold(fold(value ^ self.0, P0) ^ P2, P2);
    }

    #[inline]
    fn write_u128(&mut self, value: u128) {
        self.write_u64(value as u64);
        self.write_u64((value >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.write_u64(value as u64);
    }

    #[inline]
    fn write_u16(&mut self, value: u16) {
        self.write_u64(value as u64);
    }

    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.write_u64(value as u64);
    }
}

/// Builder for [`FastHasher`]. Use only for trusted, non-adversarial keys.
#[derive(Clone, Copy)]
pub struct FastBuildHasher(u64);

impl FastBuildHasher {
    /// Use a process-wide random seed with `std`, or zero in core-only builds.
    pub fn new() -> Self {
        #[cfg(feature = "std")]
        {
            use std::{collections::hash_map::RandomState, sync::OnceLock};
            static SEED: OnceLock<u64> = OnceLock::new();
            Self(*SEED.get_or_init(|| RandomState::new().hash_one(0u8)))
        }
        #[cfg(not(feature = "std"))]
        Self(0)
    }

    /// Use the same seed across processes.
    pub const fn with_seed(seed: u64) -> Self {
        Self(seed)
    }
}

impl Default for FastBuildHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher::with_seed(self.0)
    }
}

/// A map for trusted keys. Construct with `HashMap::default()`.
#[cfg(feature = "std")]
pub type HashMap<K, V> = std::collections::HashMap<K, V, FastBuildHasher>;

/// A set for trusted keys. Construct with `HashSet::default()`.
#[cfg(feature = "std")]
pub type HashSet<T> = std::collections::HashSet<T, FastBuildHasher>;
