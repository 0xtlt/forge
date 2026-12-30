//! Fast table hashes and portable, streaming cryptographic hashes.
//!
//! ```
//! use forge_hash::{blake3, constant_time_eq, hmac_sha256, sha256, Blake3};
//!
//! assert_eq!(sha256(b"abc").to_hex(),
//!            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
//! let mut stream = Blake3::new();
//! stream.update(b"a").update(b"bc");
//! assert_eq!(stream.finalize(), blake3(b"abc"));
//! let tag = hmac_sha256(b"example key", b"message");
//! assert!(constant_time_eq(tag.as_bytes(), tag.as_bytes()));
//! ```
//!
//! Disable the default `std` feature for a core-only build. The collection
//! aliases and runtime CPU probing require `std`. The fast hash functions
//! are for trusted keys and have no cryptographic security properties.
#![cfg_attr(not(feature = "std"), no_std)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

mod blake3;
mod digest;
mod fast;
mod sha256;

pub use blake3::{blake3, blake3_derive_key, blake3_keyed, Blake3, OutputReader};
pub use digest::{constant_time_eq, Digest, Hex};
pub use fast::{fast_hash, fast_hash_seeded, FastBuildHasher, FastHasher};
#[cfg(feature = "std")]
pub use fast::{HashMap, HashSet};
pub use sha256::{hmac_sha256, sha256, HmacSha256, Sha256};

// Both specifications use the same eight initial words. The byte order
// for inputs and digests differs, so conversions live in each algorithm.
const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];
