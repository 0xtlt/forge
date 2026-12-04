//! A switch on `1 << n` whose keys are powers of two goes on `n` modulo
//! the width instead: a table or a bitmap of the exponents, not a tree of
//! compares. What it emits and what the code computes (run on Apple Arm64
//! against a model, counts past the width included: the shift wraps).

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
