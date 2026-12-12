//! Deterministic adversarial inputs for every Forge IR decoder: the text
//! parser, the `forge-lto 3` (bincode) and `forge-lto 4` (wire) payloads and
//! the LZ4 sidecar framing. Each input is a truncated or mutated valid
//! encoding (bit flips, boundary bytes, huge varint lengths, cut and
//! duplicated ranges); every decoder must return `Err` or a module the
//! verifier can inspect, never panic or allocate from a claimed length.

use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::parse::parse_module;
use crate::print::module_to_string;
use crate::sidecar::*;
use crate::verify::verify_module;
use crate::Module;

const SAMPLE: &str = r#"
decl @ext(i64, i32 sext) -> i64 import
data @tbl local rodata align 8 = "\00\00\00\00\00\00\00\00abc" reloc 0 @ext+4
data @msg local rodata align 1 = "hi"
func @sum(i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  sig0 = (i64) -> i64
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = icmp ult v3, v0
  brif v5, block2, block3
block2:
  v6 = iadd v4, v3
  v7 = iconst.i64 1
  v8 = iadd v3, v7
  store aligned v6, v1+8
  v9 = load.i64 notrap aligned v1-8
  jump block1(v8, v6)
block3:
  v10 = stack_addr ss0+8
  v11 = symbol_addr @tbl
  v12 = trunc.i32 v4
  v13 = call @ext(v4, v12)
  v14, v15 = uadd_overflow v13, v4
  switch v15, block4 [0: block5, 1: block4]
block4:
  return v14
block5: cold
  trap 3
}
func @live(i64) -> i64 export {
block0(v0: i64):
  v1 = symbol_addr @msg
  v2 = load.i8 v1
  v3 = uext.i64 v2
  v4 = iadd v0, v3
  return v4
}
"#;

/// xorshift64*: a fixed seed makes every run see the same inputs.
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    pub(crate) fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// Byte values at encoding boundaries: varint tags (251..=253), sign bits,
/// all ones.
const INTERESTING: [u8; 12] = [0, 1, 2, 0x7f, 0x80, 0xfa, 0xfb, 0xfc, 0xfd, 0xfe, 0xff, b'\n'];

/// One to four random edits of `seed`.
pub(crate) fn mutate(seed: &[u8], rng: &mut Rng) -> Vec<u8> {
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
            // A huge length or count: 64-bit, 32-bit varint tags or a raw
            // little-endian u32::MAX.
            2 => {
                let huge: &[u8] = match rng.below(3) {
                    0 => &[0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f],
                    1 => &[0xfc, 0xff, 0xff, 0xff, 0x7f],
                    _ => &[0xff, 0xff, 0xff, 0xff],
                };
                v.splice(at..at, huge.iter().copied());
            }
            3 if at + 4 <= v.len() => v[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes()),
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

/// `FORGE_FUZZ_SCALE=N` multiplies the mutant counts for a longer local
/// campaign; the default keeps the suite under a second.
pub(crate) fn scale() -> usize {
    std::env::var("FORGE_FUZZ_SCALE").ok().and_then(|s| s.parse().ok()).unwrap_or(1)
}

/// Every prefix (short inputs) or a stride of them, then `count` mutants.
pub(crate) fn adversarial(seed: &[u8], count: usize, rng_seed: u64) -> Vec<Vec<u8>> {
    let count = count * scale();
    let step = (seed.len() / 512).max(1);
    let mut out: Vec<Vec<u8>> = (0..seed.len()).step_by(step).map(|n| seed[..n].to_vec()).collect();
    let mut rng = Rng::new(rng_seed);
    out.extend((0..count).map(|_| mutate(seed, &mut rng)));
    out
}

/// Runs `f` and fails the test, with the input, when it panics.
#[track_caller]
pub(crate) fn no_panic<R>(what: &str, input: &[u8], f: impl FnOnce() -> R) -> R {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(e) => {
            let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            let shown = &input[..input.len().min(256)];
            panic!("{what} panicked ({msg}) on {} bytes: {shown:02x?}", input.len());
        }
    }
}

/// A decoded module may be nonsense, but checking and printing it must not
/// panic either: callers verify what they decode before using it.
fn check_decoded(what: &str, input: &[u8], m: &Module) {
    let ok = no_panic(what, input, || verify_module(m).is_ok());
    if ok {
        no_panic(what, input, || module_to_string(m));
    }
}

#[test]
fn text_parser_survives_adversarial_input() {
    let mut seeds: Vec<Vec<u8>> = vec![SAMPLE.as_bytes().to_vec()];
    // Huge numbers, indices and sizes where the grammar takes integers.
    for line in [
        "func @f() {\n  ss0 = slot 18446744073709551615 align 18446744073709551615\nblock0:\n  return\n}\n",
        "func @f() {\n  ss0 = slot 4294967295 align 0\nblock0:\n  return\n}\n",
        "func @f() {\n  ss0 = slot 8 align 3\nblock0:\n  return\n}\n",
        "func @f() {\nblock4294967295:\n  return\n}\n",
        "func @f() -> i64 {\nblock0:\n  v4294967295 = iconst.i64 99999999999999999999999\n  return v4294967295\n}\n",
        "func @f() {\nblock0:\n  jump block4294967295\n}\n",
        "func @f() {\n  ss4294967295 = slot 8 align 8\nblock0:\n  v0 = stack_addr ss4294967295+18446744073709551615\n  return\n}\n",
        "data @d local rodata align 4294967296 = \"\\ff\\0\" reloc 18446744073709551615 @d+-9223372036854775808\n",
        "data @d local rodata align 1 = \"\\",
        "func @f(",
        "decl @x(i64, i64, i64, i64, i64, i64, i64, i64, i64) -> (i64, i64) import\n",
        "func @f() {\nblock0:\n  switch v0, block0 [18446744073709551615: block0, 0: block0, 0: block0]\n}\n",
    ] {
        seeds.push(line.as_bytes().to_vec());
    }
    {
        for (k, seed) in seeds.iter().enumerate() {
            for input in adversarial(seed, 1000, 0x7e57 + k as u64) {
                let text = String::from_utf8_lossy(&input);
                if let Ok(m) = no_panic("parse_module", &input, || parse_module(&text)) {
                    check_decoded("parsed module", &input, &m);
                }
            }
        }
    }
}

#[test]
fn deeply_nested_or_huge_text_fails_cleanly() {
    // Long runs of one token must neither recurse per token nor allocate
    // from a claimed size.
    for src in [
        "(".repeat(100_000),
        format!("func @f() {{\nblock0:\n  return{}\n}}\n", " v0,".repeat(50_000)),
        format!("data @d local rodata align 1 = \"{}\"\n", "\\ff".repeat(100_000)),
        "\u{feff}\u{0}\u{ffff}".repeat(10_000),
    ] {
        let _ = no_panic("parse_module", src.as_bytes(), || parse_module(&src));
    }
}

#[test]
fn binary_and_wire_payloads_survive_adversarial_input() {
    let m = parse_module(SAMPLE).unwrap();
    let bin = encode_binary_module(&m).unwrap();
    let wire = encode_wire_module(&m).unwrap();
    assert_eq!(module_to_string(&decode_binary_module(&bin).unwrap()), module_to_string(&m));
    assert_eq!(module_to_string(&decode_wire_module(&wire).unwrap()), module_to_string(&m));
    {
        for input in adversarial(&bin, 4000, 0xb1) {
            if let Ok(d) = no_panic("decode_binary_module", &input, || decode_binary_module(&input)) {
                check_decoded("binary module", &input, &d);
            }
            if let Ok((index, bodies)) = no_panic("decode_binary_index", &input, || decode_binary_index(&input)) {
                let keep: Vec<bool> = (0..index.funcs.len()).map(|i| i % 2 == 0).collect();
                let _ = no_panic("encode_pruned_binary", &input, || encode_pruned_binary(&index.decls, &index.funcs, bodies, &keep, 1 << 20));
            }
        }
        for input in adversarial(&wire, 4000, 0x5ee) {
            if let Ok(d) = no_panic("decode_wire_module", &input, || decode_wire_module(&input)) {
                check_decoded("wire module", &input, &d);
            }
            if let Ok((index, bodies)) = no_panic("decode_wire_index", &input, || decode_wire_index(&input)) {
                let keep: Vec<bool> = (0..index.funcs.len()).map(|i| i % 2 == 1).collect();
                let _ = no_panic("encode_pruned_wire", &input, || encode_pruned_wire(&index.decls, &index.funcs, bodies, &keep, 1 << 20));
                let _ = no_panic("decode_wire_indexed_module", &input, || decode_wire_indexed_module(index, bodies, Some(&keep), false));
            }
        }
    }
}

#[test]
fn huge_claimed_lengths_are_refused_before_allocating() {
    // A 4-byte index length past the payload, and indices whose first
    // collection claims u32::MAX / u64::MAX entries.
    let mut inputs: Vec<Vec<u8>> = vec![u32::MAX.to_le_bytes().to_vec(), vec![]];
    for tag in [&[0xfc, 0xff, 0xff, 0xff, 0xff][..], &[0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff], &[0xfb, 0xff, 0xff]] {
        let mut payload = Vec::new();
        payload.extend_from_slice(&((tag.len() * 4) as u32).to_le_bytes());
        for _ in 0..4 {
            payload.extend_from_slice(tag);
        }
        inputs.push(payload);
    }
    for input in &inputs {
        assert!(no_panic("decode_binary_module", input, || decode_binary_module(input)).is_err());
        assert!(no_panic("decode_wire_module", input, || decode_wire_module(input)).is_err());
    }
}

#[test]
fn sidecar_framing_survives_adversarial_input() {
    let m = parse_module(SAMPLE).unwrap();
    let wire = encode_wire_module(&m).unwrap();
    // Raw, LZ4 (padded past MIN_BODY so it compresses) and chunked frames.
    let mut raw = b"forge-lto 7 0 0 2\nsum\nlive\n".to_vec();
    write_binary_body(&mut raw, &wire).unwrap();
    let mut lz4 = b"forge-lto 7 0 0 2\nsum\nlive\n".to_vec();
    let big: Vec<u8> = wire.iter().copied().cycle().take(40 << 10).collect();
    write_binary_body(&mut lz4, &big).unwrap();
    assert!(lz4.windows(4).any(|w| w == b"\xffLZ4"));
    let mut text = Vec::new();
    write_body(&mut text, &SAMPLE.repeat(400)).unwrap();
    let mut seeds = vec![raw, lz4, text];
    // Hand-made chunked frames: a 4 GiB claim, and a chunk longer than
    // its input.
    let mut chunked = b"forge-lto 7 0 0 0\n\xffLZB".to_vec();
    chunked.extend_from_slice(&u32::MAX.to_le_bytes());
    seeds.push(chunked.clone());
    chunked.truncate(chunked.len() - 4);
    chunked.extend_from_slice(&16u32.to_le_bytes());
    chunked.extend_from_slice(&u32::MAX.to_le_bytes());
    seeds.push(chunked);
    {
        for (k, seed) in seeds.iter().enumerate() {
            for input in adversarial(seed, 500, 0x51de + k as u64) {
                if let Ok((bytes, start)) = no_panic("decode_split", &input, || decode_split(input.clone())) {
                    assert!(start <= bytes.len());
                    let body = &bytes[start..];
                    if let Ok(d) = no_panic("decode_wire_module", &input, || decode_wire_module(body)) {
                        check_decoded("framed wire module", &input, &d);
                    }
                }
            }
        }
    }
}
