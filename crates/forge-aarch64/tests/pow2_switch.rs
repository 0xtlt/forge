//! A switch whose keys are powers of two goes on their exponents: a table
//! or a bitmap, not a tree of compares. On `1 << n`, on `n` modulo the
//! width; on another value with six keys or more, on its trailing zeros
//! when it has a single bit set. What it emits and what the code computes
//! (run on Apple Arm64 against a model, counts past the width and values
//! of no or several bits included).

mod common;

use common::narrow::*;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn run(w: &[u32], f: impl Fn(u64) -> u64) {
    let jit = common::guards::Jit::new(w);
    for n in (0..200).chain([u64::MAX, 1 << 40, 0xffff_ff1f]) {
        assert_eq!(jit.call([n, 0, 0, 0]), f(n), "{n}: {w:08x?}");
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn run(_: &[u32], _: impl Fn(u64) -> u64) {}

/// `switch (1 << n)` over `keys`, case `i` returning `10 + i`, default 99.
fn pow2_switch(ty: &str, keys: &[u64]) -> String {
    let arms: Vec<String> = keys.iter().enumerate().map(|(i, k)| format!("{k}: block{}", i + 2)).collect();
    let mut src = format!(
        "func @f(i64) -> i64 export {{
block0(n: i64):
  c = trunc.{ty} n
  one = iconst.{ty} 1
  bit = ishl one, c
  switch bit, block1 [{}]
block1:
  d = iconst.i64 99
  return d
", arms.join(", "));
    for i in 0..keys.len() {
        src += &format!("block{}:\n  r{i} = iconst.i64 {}\n  return r{i}\n", i + 2, 10 + i);
    }
    src + "}"
}

fn model(bits: u32, keys: &[u64]) -> impl Fn(u64) -> u64 + '_ {
    move |n| {
        let bit = 1u64 << (n % bits as u64);
        keys.iter().position(|&k| k == bit).map_or(99, |i| 10 + i as u64)
    }
}

fn cond_branches(w: &[u32]) -> usize {
    count(w, |w| w & 0xff00_0010 == 0x5400_0000) + count(w, is_cbz) + count(w, is_tbz)
}

#[test]
fn a_switch_on_a_power_of_two_dispatches_on_the_exponent() {
    for (ty, bits) in [("i32", 32), ("i64", 64), ("i8", 8), ("i16", 16)] {
        let keys: Vec<u64> = (0..bits.min(9)).map(|k| 1 << k).collect();
        let w = compile(&pow2_switch(ty, &keys));
        assert!(cond_branches(&w) <= 2, "{ty}: {w:08x?}");
        assert_eq!(count(&w, is_and_imm), 1, "{ty}: {w:08x?}");
        run(&w, model(bits, &keys));
    }
}

#[test]
fn sparse_or_mixed_keys_keep_their_switch() {
    // A key that is no power of two: the switch stays on the value.
    let keys = [1, 2, 4, 8, 24];
    let w = compile(&pow2_switch("i32", &keys));
    assert_eq!(count(&w, is_and_imm), 0, "{w:08x?}");
    run(&w, model(32, &keys));
    // Exponents too far apart for a table: a tree, without the `and`.
    let keys = [1, 1 << 30, 1 << 62];
    let w = compile(&pow2_switch("i64", &keys));
    assert_eq!(count(&w, is_and_imm), 0, "{w:08x?}");
    run(&w, model(64, &keys));
}

/// `switch x` over `keys`, case `i` returning `10 + i`, default 99.
fn value_switch(ty: &str, keys: &[u64]) -> String {
    let arms: Vec<String> = keys.iter().enumerate().map(|(i, k)| format!("{k}: block{}", i + 2)).collect();
    let mut src = format!(
        "func @f(i64) -> i64 export {{
block0(n: i64):
  x = trunc.{ty} n
  switch x, block1 [{}]
block1:
  d = iconst.i64 99
  return d
", arms.join(", "));
    for i in 0..keys.len() {
        src += &format!("block{}:\n  r{i} = iconst.i64 {}\n  return r{i}\n", i + 2, 10 + i);
    }
    src + "}"
}

/// `rbit w/x, w/x`.
fn is_rbit(w: u32) -> bool {
    w & 0x7fff_fc00 == 0x5ac0_0000
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn run_values(w: &[u32], bits: u32, keys: &[u64]) {
    let jit = common::guards::Jit::new(w);
    let mask = if bits == 64 { u64::MAX } else { (1 << bits) - 1 };
    let mut xs: Vec<u64> = (0..300).collect();
    for k in 0..64 {
        xs.extend([1 << k, (1 << k) | 1, (1 << k) | (1 << 63), (1u64 << k).wrapping_neg()]);
    }
    for x in xs {
        let want = keys.iter().position(|&k| k == x & mask).map_or(99, |i| 10 + i as u64);
        assert_eq!(jit.call([x, 0, 0, 0]), want, "{x:x}: {w:08x?}");
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn run_values(_: &[u32], _: u32, _: &[u64]) {}

#[test]
fn many_power_of_two_keys_dispatch_on_trailing_zeros() {
    for (ty, bits, keys) in [
        ("i32", 32, (0..18).map(|k| 1 << k).collect::<Vec<u64>>()),
        ("i64", 64, (40..47).map(|k| 1 << k).collect()),
        ("i64", 64, vec![1 << 63, 1 << 62, 1 << 60, 1 << 59, 1 << 58, 1 << 57]),
        ("i16", 16, (8..16).map(|k| 1 << k).collect()),
        ("i8", 8, (0..8).map(|k| 1 << k).collect()),
    ] {
        let w = compile(&value_switch(ty, &keys));
        assert_eq!(count(&w, is_rbit), 1, "{ty} {keys:x?}: {w:08x?}");
        assert!(cond_branches(&w) <= 2, "{ty} {keys:x?}: {w:08x?}");
        run_values(&w, bits, &keys);
    }
}

#[test]
fn few_power_of_two_keys_keep_their_compares() {
    let keys = [1, 2, 4, 8, 16];
    let w = compile(&value_switch("i32", &keys));
    assert_eq!(count(&w, is_rbit), 0, "{w:08x?}");
    run_values(&w, 32, &keys);
}

#[test]
fn an_exhaustive_switch_on_powers_of_two_needs_no_single_bit_test() {
    let keys: Vec<u64> = (0..8).map(|k| 1 << k).collect();
    let src = value_switch("i32", &keys).replace("  d = iconst.i64 99\n  return d\n", "  trap 1\n");
    let w = compile(&format!("unreachable_traps\n{src}"));
    assert_eq!(count(&w, is_rbit), 1, "{w:08x?}");
    // No `tst x, x - 1` and no range check: only valid keys come here.
    assert_eq!(count(&w, |w| w & 0x7f20_001f == 0x6a00_001f), 0, "{w:08x?}");
    assert_eq!(cond_branches(&w), 0, "{w:08x?}");
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let jit = common::guards::Jit::new(&w);
        for (i, &k) in keys.iter().enumerate() {
            assert_eq!(jit.call([k, 0, 0, 0]), 10 + i as u64, "{k:x}: {w:08x?}");
        }
    }
}
