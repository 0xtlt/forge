//! Deterministic adversarial-input helpers for the parser tests: truncated
//! and mutated copies of valid inputs (bit flips, boundary bytes, huge
//! lengths, cut and duplicated ranges) and a panic catcher that reports the
//! input. `FORGE_FUZZ_SCALE=N` multiplies the mutant counts for a longer
//! local campaign.

use std::panic::{AssertUnwindSafe, catch_unwind};

/// xorshift64*: a fixed seed makes every run see the same inputs.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

const INTERESTING: [u8; 14] = [0, 1, 2, 0x7f, 0x80, 0xfe, 0xff, b'\n', b'[', b']', b'(', b'"', b'*', b'='];

/// One to four random edits of `seed`.
pub fn mutate(seed: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut v = seed.to_vec();
    for _ in 0..1 + rng.below(4) {
        let at = rng.below(v.len() + 1);
        match rng.below(8) {
            0 if !v.is_empty() => {
                let i = at.min(v.len() - 1);
                v[i] ^= 1 << rng.below(8);
            }
            1 if !v.is_empty() => {
                let i = at.min(v.len() - 1);
                v[i] = INTERESTING[rng.below(INTERESTING.len())];
            }
            // Huge 32/64-bit lengths, counts and offsets, or a LEB128 that
            // never ends.
            2 => {
                let huge: &[u8] = match rng.below(4) {
                    0 => &[0xff, 0xff, 0xff, 0xff],
                    1 => &[0xff, 0xff, 0xff, 0x7f],
                    2 => &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
                    _ => &[0xff; 12],
                };
                if at + huge.len() <= v.len() && rng.below(2) == 0 {
                    v[at..at + huge.len()].copy_from_slice(huge);
                } else {
                    v.splice(at..at, huge.iter().copied());
                }
            }
            3 if at + 8 <= v.len() => {
                let x = [0x8000_0000u64, 0xffff_fff0, u64::MAX / 2, rng.next() & 0xffff][rng.below(4)];
                v[at..at + 8].copy_from_slice(&x.to_le_bytes());
            }
            4 if !v.is_empty() => {
                let end = (at + 1 + rng.below(16)).min(v.len());
                v.drain(at.min(end)..end);
            }
            5 if !v.is_empty() => {
                let start = rng.below(v.len());
                let end = (start + 1 + rng.below(32)).min(v.len());
                let chunk = v[start..end].to_vec();
                v.splice(at..at, chunk);
            }
            6 => v.truncate(at),
            _ if !v.is_empty() => {
                let i = at.min(v.len() - 1);
                v[i] = rng.next() as u8;
            }
            _ => v.push(rng.next() as u8),
        }
    }
    v
}

pub fn scale() -> usize {
    std::env::var("FORGE_FUZZ_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1)
}

/// Proper prefixes of `seed` (a stride of them when long), then
/// `count * scale()` mutants.
pub fn adversarial(seed: &[u8], count: usize, rng_seed: u64) -> Vec<Vec<u8>> {
    let step = (seed.len() / 256).max(1);
    let mut out: Vec<Vec<u8>> = (0..seed.len()).step_by(step).map(|n| seed[..n].to_vec()).collect();
    let mut rng = Rng::new(rng_seed);
    out.extend((0..count * scale()).map(|_| mutate(seed, &mut rng)));
    out
}

/// Runs `f`; a panic fails the test with the input's byte length and up to
/// its first 256 bytes.
#[track_caller]
pub fn no_panic<R>(what: &str, input: &[u8], f: impl FnOnce() -> R) -> R {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(e) => {
            let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            let shown = &input[..input.len().min(256)];
            panic!("{what} panicked ({msg}) on {} bytes: {shown:02x?}", input.len());
        }
    }
}
