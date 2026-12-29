# Hashing with Forge Std

The `hash` feature adds `forge_std::hash`. It is opt-in. The default features
remain JSON, YAML and TOML. Both the facade and `forge-hash` work with
Rust 1.85 or newer. The hash crate has no dependencies or build script.

## Add the module

Run these commands from a Rust package to install the sources and prebuild
them in the local Forge store.

```sh
forge std add hash
forge std warm hash
forge std warm --release hash
```

Adding `hash` keeps existing format selections and local source edits.
For a new project that needs both JSON and hashes, run
`forge std add json hash`. Commit the generated `forge-libs/` directory and
the Cargo changes. Subsequent builds work with ordinary Cargo.

The equivalent dependency for hash alone, given that source tree, is

```toml
[dependencies]
forge-std = { path = "forge-libs/forge-std", default-features = false, features = ["hash"] }
```

## Hash bytes and verify a tag

SHA-256 and BLAKE3 both return a 32-byte `Digest`. Use `as_bytes()` to
borrow the bytes, `into_bytes()` to take the array, and `to_hex()` for
64 lowercase digits stored on the stack. Formatting the digest prints
the same digits.

```rust
use forge_std::hash::{constant_time_eq, hmac_sha256, sha256, HmacSha256, Sha256};

let mut h = Sha256::new();
h.update(b"ab").update(b"c");
assert_eq!(h.finalize(), sha256(b"abc"));
assert_eq!(h.finalize().to_hex(),
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

let key = b"example key";
let mut mac = HmacSha256::new(key);
mac.update(b"ab").update(b"c");
let tag = hmac_sha256(key, b"abc");
assert!(constant_time_eq(mac.finalize().as_bytes(), tag.as_bytes()));
```

In a protocol, keep the authentication key secret and compare the tag
from the peer with the complete expected tag. `constant_time_eq` treats
lengths as public. For equal lengths it accumulates all byte differences
with an optimization barrier. `Digest` equality uses this comparison.
Portable Rust cannot guarantee the timing of the final machine code.

## Keyed BLAKE3, derivation and extended output

Choose a unique, stable context string per application and purpose. Supply
high-entropy key material to `blake3_derive_key`. Use a dedicated password
hashing algorithm for passwords.

```rust
use forge_std::hash::{blake3, blake3_derive_key, blake3_keyed, Blake3};

let context = "example.org 2026-01-01 record authentication v1";
let material = [7; 32]; // Example only. Use secret key material in an application.
let key = blake3_derive_key(context, &material);
let mut derive = Blake3::new_derive_key(context);
derive.update(&material);
assert_eq!(derive.finalize().into_bytes(), key);
let mut keyed = Blake3::new_keyed(&key);
keyed.update(b"record");
assert_eq!(keyed.finalize(), blake3_keyed(&key, b"record"));

let mut h = Blake3::new();
h.update(b"ab").update(b"c");
let mut all = [0; 96];
h.finalize_xof(&mut all);
assert_eq!(blake3(b"abc").as_bytes(), &all[..32]);

let mut reader = h.output_reader();
let mut parts = [0; 96];
reader.fill(&mut parts[..17]);
reader.fill(&mut parts[17..]);
assert_eq!(parts, all);
```

Finalization preserves the running state. Each `finalize_xof` starts at
byte zero. An `OutputReader` advances across calls to `fill`.

## Fast hash tables

Use these hashes for trusted, non-adversarial keys. They are unsuitable for
authentication, tamper detection and tables exposed to hostile keys.

```rust
use forge_std::hash::{fast_hash, fast_hash_seeded, FastBuildHasher, HashMap, HashSet};

let mut counts = HashMap::default();
*counts.entry("apple").or_insert(0) += 1;
assert_eq!(counts["apple"], 1);

let mut seen = HashSet::with_hasher(FastBuildHasher::with_seed(42));
assert!(seen.insert("apple"));
assert_eq!(fast_hash(b"abc"), fast_hash_seeded(b"abc", 0));
```

`FastBuildHasher::new()` and `Default` reuse one randomized process seed.
`with_seed(u64)` selects a deterministic seed. `FastHasher::new()` starts
at zero. A write hashes one field, so splitting the same bytes across
writes may change the result. Fast hash outputs may change across releases.

## Core-only builds and acceleration

Depend directly on `forge-hash` to avoid the facade and disable `std`.

```toml
[dependencies]
forge-hash = { path = "forge-libs/forge-hash", default-features = false }
```

Import the functions from `forge_hash`. All hash and digest operations work
without an allocator. Collection aliases require `std`, and the default
builder seed is zero without it.

With `std`, SHA-256 selects SHA-NI with SSSE3 and SSE4.1 on x86-64 or SHA2
on AArch64 at runtime. BLAKE3 processes eight chunks with AVX2, or four
with SSSE3 and SSE4.1 or little-endian AArch64 NEON. Other targets use
portable code. Core-only builds use the features enabled for the target.

The test suite includes [SHA-256 examples](https://csrc.nist.gov/pubs/fips/180-4/upd1/final),
[the seven HMAC cases](https://www.rfc-editor.org/rfc/rfc4231.html#section-4)
and [BLAKE3 vectors](https://github.com/BLAKE3-team/BLAKE3/blob/master/test_vectors/test_vectors.json)
for all three modes and extendable output.
