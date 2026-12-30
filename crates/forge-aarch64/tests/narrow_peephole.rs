//! The narrow-operation cleanups: no `uxtb` for a byte whose register is
//! already zero-extended (masks, shifts, bounded sums, range checks), zero
//! stores to adjacent bytes merged, and `tbz` on the source of a one-bit
//! `and` that stays. What each emits, the cases each must leave alone, and
//! what the code computes (run on Apple Arm64 against a model).

mod common;

use common::narrow::*;

/// Runs `w` on each argument list (Apple Arm64 only).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn run(w: &[u32], cases: impl IntoIterator<Item = ([u64; 4], u64)>) {
    let jit = common::guards::Jit::new(w);
    for (args, want) in cases {
        assert_eq!(jit.call(args), want, "{args:x?}: {w:08x?}");
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn run(_: &[u32], _: impl IntoIterator<Item = ([u64; 4], u64)>) {}

/// Bytes 0, 1, 2, ... 255 and some words around them.
fn bytes() -> Vec<u64> {
    let mut v: Vec<u64> = (0..256).collect();
    v.extend([0x100, 0x1ff, 0xffff_ff30, 0x1234_5678_9abc_def0, u64::MAX, 1 << 63]);
    v
}

#[test]
fn the_top_byte_of_a_word_needs_no_extension() {
    let w = compile(
        "func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 56
  v2 = ushr v0, v1
  v3 = trunc.i8 v2
  v4 = uext.i64 v3
  return v4
}",
    );
    assert_eq!(count(&w, is_uxtb), 0, "{w:08x?}");
    run(&w, bytes().into_iter().map(|x| {
        let a = x << 3 | x << 56;
        ([a, 0, 0, 0], a >> 56)
    }));
}

#[test]
fn a_middle_byte_is_one_bitfield_extract() {
    // `(x >> 8) as u8` compared: `ubfx` + `cmp`, not `lsr` + `uxtb` + `cmp`.
    let w = compile(
        "func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 8
  v3 = ushr v0, v2
  v4 = trunc.i8 v3
  v5 = iconst.i8 200
  v6 = icmp ugt v4, v5
  v7 = uext.i64 v6
  return v7
}",
    );
    assert_eq!(count(&w, is_uxtb), 0, "{w:08x?}");
    run(&w, bytes().into_iter().map(|x| ([x << 8 | 0xff | x << 40, 0, 0, 0], ((x & 0xff) > 200) as u64)));
}

#[test]
fn masked_bytes_compare_without_extension() {
    let w = compile(
        "func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 127
  v3 = band v0, v2
  v4 = trunc.i8 v3
  v5 = trunc.i8 v1
  v6 = icmp ult v4, v5
  v7 = uext.i64 v6
  return v7
}",
    );
    assert_eq!(count(&w, is_uxtb), 0, "{w:08x?}");
    let mut cases = Vec::new();
    for a in bytes() {
        for b in [0u64, 1, 0x40, 0x7f, 0x80, 0xff, 0x1_01, u64::MAX] {
            cases.push(([a, b, 0, 0], ((a & 0x7f) < (b & 0xff)) as u64));
        }
    }
    run(&w, cases);
}

/// `uext.i64 (trunc.i8 (x & mx) <op> trunc.i8 (y & my))`.
fn narrow_op(op: &str, mx: u64, my: u64) -> Vec<u32> {
    compile(&format!(
        "func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 {mx}
  v3 = band v0, v2
  v4 = trunc.i8 v3
  v5 = iconst.i64 {my}
  v6 = band v1, v5
  v7 = trunc.i8 v6
  v8 = {op} v4, v7
  v9 = uext.i64 v8
  return v9
}}"
    ))
}

#[test]
fn a_sum_that_cannot_wrap_needs_no_extension() {
    let w = narrow_op("iadd", 0x3f, 0x3f);
    assert_eq!(count(&w, is_uxtb), 0, "{w:08x?}");
    run(&w, bytes().into_iter().map(|x| ([x, !x, 0, 0], (x & 0x3f) + (!x & 0x3f))));
    // `or` / `xor` / `and` of bytes: bytes.
    for op in ["bor", "bxor", "band"] {
        let w = narrow_op(op, 0xff, 0xf0);
        assert_eq!(count(&w, is_uxtb), 0, "{op}: {w:08x?}");
    }
}

#[test]
fn a_sum_that_may_wrap_keeps_its_extension() {
    let w = narrow_op("iadd", 0xff, 0xff);
    assert_eq!(count(&w, is_uxtb), 1, "{w:08x?}");
    run(&w, [([0xff, 0xff, 0, 0], 0xfe), ([0x80, 0x80, 0, 0], 0), ([3, 4, 0, 0], 7)]);
    // A difference may go below zero.
    let w = narrow_op("isub", 0x3f, 0x3f);
    assert_eq!(count(&w, is_uxtb), 1, "{w:08x?}");
    run(&w, [([0, 1, 0, 0], 0xff), ([5, 3, 0, 0], 2)]);
    // A product may pass 8 bits.
    let w = narrow_op("imul", 0x3f, 0x3f);
    assert_eq!(count(&w, is_uxtb), 1, "{w:08x?}");
    run(&w, [([0x3f, 0x3f, 0, 0], (0x3f * 0x3f) & 0xff)]);
}

/// `c - 48` (`c`: the low byte of the argument) used after the check
/// `c - check <= k` that `jumps` leads to: returned when the check holds,
/// 99 otherwise. With `bypass`, a nonzero second argument skips the check.
fn digit(check: u8, k: u8, bypass: bool) -> Vec<u32> {
    let entry = if bypass {
        "  v20 = iconst.i64 0\n  v21 = icmp ne v1, v20\n  brif v21, block1, block3\nblock3:\n"
    } else {
        ""
    };
    compile(&format!(
        "func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 255
  v3 = band v0, v2
  v4 = trunc.i8 v3
  v5 = iconst.i8 208
  v6 = iadd v4, v5
  v7 = iconst.i8 {}
  v8 = iadd v4, v7
  v9 = iconst.i8 {k}
{entry}  v10 = icmp ule v8, v9
  brif v10, block1, block2
block1:
  v11 = uext.i64 v6
  return v11
block2:
  v12 = iconst.i64 99
  return v12
}}",
        (256 - check as u32) as u8
    ))
}

#[test]
fn a_digit_after_its_range_check_needs_no_extension() {
    for (check, k) in [(48, 9), (49, 8), (48, 5)] {
        let w = digit(check, k, false);
        assert_eq!(count(&w, is_uxtb), 0, "{check} {k}: {w:08x?}");
        run(&w, bytes().into_iter().map(|x| {
            let c = x & 0xff;
            let want = if c.wrapping_sub(check as u64) & 0xff <= k as u64 { c - 48 } else { 99 };
            ([x, 0, 0, 0], want)
        }));
    }
}

#[test]
fn a_digit_reached_around_its_check_keeps_its_extension() {
    let w = digit(48, 9, true);
    assert_eq!(count(&w, is_uxtb), 1, "{w:08x?}");
    run(&w, [([0x21, 1, 0, 0], 0xf1), ([0x35, 1, 0, 0], 5), ([0x35, 0, 0, 0], 5), ([0x21, 0, 0, 0], 99)]);
    // A check from below the subtracted base: `c - 47 <= 9` lets `c = 47`
    // through, where `c - 48` wraps.
    let w = digit(47, 9, false);
    assert_eq!(count(&w, is_uxtb), 1, "{w:08x?}");
    run(&w, [([47, 0, 0, 0], 0xff), ([48, 0, 0, 0], 0), ([56, 0, 0, 0], 8), ([57, 0, 0, 0], 99)]);
}

/// `p[..n]` read as a decimal number up to the first non-digit (a byte
/// loop: the digit is checked in the loop and used after).
#[test]
fn a_digit_loop_runs_without_extension() {
    let w = compile(
        "func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2, v2)
block1(v3: i64, v4: i64):
  v5 = icmp eq v3, v1
  brif v5, block4, block2
block2:
  v6 = iadd v0, v3
  v7 = load.i8 v6
  v8 = iconst.i8 208
  v9 = iadd v7, v8
  v10 = iconst.i8 9
  v11 = icmp ule v9, v10
  brif v11, block3, block4
block3:
  v12 = uext.i64 v9
  v13 = iconst.i64 10
  v14 = imul v4, v13
  v15 = iadd v14, v12
  v16 = iconst.i64 1
  v17 = iadd v3, v16
  jump block1(v17, v15)
block4:
  return v4
}",
    );
    assert_eq!(count(&w, is_uxtb), 0, "{w:08x?}");
    let inputs: [&[u8]; 5] = [b"12345", b"907x1", b"", b"/0", b"18446744"];
    run(&w, inputs.iter().map(|s| {
        let want = s.iter().take_while(|c| c.is_ascii_digit()).fold(0u64, |n, &c| n * 10 + (c - b'0') as u64);
        ([s.as_ptr() as u64, s.len() as u64, 0, 0], want)
    }));
}

#[test]
fn a_param_fed_only_by_checked_digits_needs_no_extension() {
    let src = |other: &str| {
        format!(
            "func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 255
  v3 = band v0, v2
  v4 = trunc.i8 v3
  v5 = iconst.i8 208
  v6 = iadd v4, v5
  v7 = iconst.i8 9
  v8 = icmp ule v6, v7
  brif v8, block1(v6), block2
block2:
  v9 = iconst.i64 0
  v10 = icmp ne v1, v9
  brif v10, block1({other}), block3
block1(v11: i8):
  v12 = uext.i64 v11
  return v12
block3:
  v13 = iconst.i64 99
  return v13
}}"
        )
    };
    // The other way in brings a constant.
    let mut w = compile(&src("v7"));
    assert_eq!(count(&w, is_uxtb), 0, "{w:08x?}");
    run(&w, [([0x35, 0, 0, 0], 5), ([0x21, 1, 0, 0], 9), ([0x21, 0, 0, 0], 99)]);
    // ... or the unchecked digit.
    w = compile(&src("v6"));
    assert_eq!(count(&w, is_uxtb), 1, "{w:08x?}");
    run(&w, [([0x35, 0, 0, 0], 5), ([0x21, 1, 0, 0], 0xf1), ([0x21, 0, 0, 0], 99)]);
}

/// `n` zero stores of `ty` from `p + first`, `step` bytes apart, each with
/// `flags`, then `between` after the `k`-th; returns `ret` (or 0).
fn stores(ty: &str, first: i64, step: i64, n: i64, flags: &str, between: (i64, &str), ret: &str) -> Vec<u32> {
    let mut body = format!("  v1 = iconst.{ty} 0\n");
    for k in 0..n {
        if k == between.0 {
            body.push_str(between.1);
        }
        body.push_str(&format!("  store {flags}v1, v0+{}\n", first + k * step));
    }
    let ret = if ret.is_empty() { "  v99 = iconst.i64 0\n  return v99".to_string() } else { ret.to_string() };
    compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(v0: i64, v9: i64):\n{body}{ret}\n}}"))
}

/// Runs `w` on a 32-byte buffer of 0xa0, 0xa1, ... (`p` its start, the second
/// argument `q` its address plus `q_off`): the result and the buffer.
fn on_buffer(w: &[u32], q_off: u64) -> Option<(u64, [u8; 32])> {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return None;
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let jit = common::guards::Jit::new(w);
        let mut buf = [0u8; 32];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = 0xa0 + i as u8;
        }
        let p = buf.as_mut_ptr() as u64;
        let r = jit.call([p, p + q_off, 0, 0]);
        return Some((r, buf));
    }
    #[allow(unreachable_code)]
    {
        let _ = (w, q_off);
        None
    }
}

/// The buffer `on_buffer` starts with, zero over `zero`.
fn zeroed(zero: std::ops::Range<usize>) -> [u8; 32] {
    let mut b = [0u8; 32];
    for (i, x) in b.iter_mut().enumerate() {
        *x = if zero.contains(&i) { 0 } else { 0xa0 + i as u8 };
    }
    b
}

#[test]
fn adjacent_zero_bytes_are_one_store() {
    let none = (-1, "");
    for (first, n, want) in [(0, 4, vec![4]), (1, 7, vec![4, 4]), (0, 16, vec![16]), (3, 2, vec![2]), (8, 8, vec![8])] {
        let w = stores("i8", first, 1, n, "", none, "");
        assert_eq!(zero_stores(&w), want, "{first} {n}: {w:08x?}");
        if let Some((_, buf)) = on_buffer(&w, 0) {
            assert_eq!(buf, zeroed(first as usize..(first + n) as usize), "{first} {n}");
        }
    }
    // Halfwords and words too, and a gap stays a gap.
    let w = stores("i16", 0, 2, 4, "", none, "");
    assert_eq!(zero_stores(&w), vec![8], "{w:08x?}");
    let w = stores("i8", 0, 2, 3, "", none, "");
    assert_eq!(zero_stores(&w), vec![1, 1, 1], "{w:08x?}");
}

#[test]
fn volatile_zero_stores_stay_apart() {
    let w = stores("i8", 0, 1, 4, "volatile ", (-1, ""), "");
    assert_eq!(zero_stores(&w), vec![1, 1, 1, 1], "{w:08x?}");
    if let Some((_, buf)) = on_buffer(&w, 0) {
        assert_eq!(buf, zeroed(0..4));
    }
}

#[test]
fn zero_stores_do_not_move_past_a_load_of_their_bytes() {
    // The load reads byte 1 before it is cleared: the first store may not
    // join the later ones, which would move it past the load...
    let load = "  v5 = load.i8 v0+1\n";
    let ret = "  v6 = uext.i64 v5\n  return v6";
    let w = stores("i8", 0, 1, 3, "", (1, load), ret);
    assert_eq!(zero_stores(&w), vec![1, 2], "{w:08x?}");
    if let Some((r, buf)) = on_buffer(&w, 0) {
        assert_eq!((r, buf), (0xa1, zeroed(0..3)));
    }
    // ... and a load of a byte cleared before it reads zero.
    let load = "  v5 = load.i8 v0+0\n";
    let w = stores("i8", 0, 1, 3, "", (1, load), ret);
    assert_eq!(zero_stores(&w), vec![1, 2], "{w:08x?}");
    if let Some((r, buf)) = on_buffer(&w, 0) {
        assert_eq!((r, buf), (0, zeroed(0..3)));
    }
}

/// `ldrb w, [x, #imm]` / `ldurb w, [x, #imm]`.
fn is_ldrb(w: u32) -> bool {
    w & 0xffc0_0000 == 0x3940_0000 || w & 0xffe0_0c00 == 0x3840_0000
}

#[test]
fn zero_stores_do_not_move_before_a_load_of_other_bytes() {
    // The load may fault: a store after it must not be done before it,
    // even of other bytes off the same base.
    let load = "  v5 = load.i8 v0+4\n";
    let ret = "  v6 = uext.i64 v5\n  return v6";
    let w = stores("i8", 0, 1, 2, "", (1, load), ret);
    assert_eq!(zero_stores(&w), vec![1, 1], "{w:08x?}");
    let load_at = w.iter().position(|&w| is_ldrb(w)).expect("the load");
    let last_store = w.iter().rposition(|&w| zero_store_bytes(w).is_some()).unwrap();
    assert!(load_at < last_store, "{w:08x?}");
    if let Some((r, buf)) = on_buffer(&w, 0) {
        assert_eq!((r, buf), (0xa4, zeroed(0..2)));
    }
    let w = stores("i8", 0, 1, 4, "", (2, "  v5 = load.i8 v0+9\n"), ret);
    assert_eq!(zero_stores(&w), vec![2, 2], "{w:08x?}");
    if let Some((r, buf)) = on_buffer(&w, 0) {
        assert_eq!((r, buf), (0xa9, zeroed(0..4)));
    }
}

#[test]
fn zero_stores_do_not_move_past_raw_or_asm_code() {
    // `ldrb w0, [x0]` from a raw/asm instruction between two zeroed words: the
    // first word must be zero when it reads, and the second word not yet
    // stored, so the two stores do not pair across it.
    for prefix in ["raw", "asm"] {
        let w = compile(&format!(
            "decl @__forge_a64_{prefix}_39400000_Dn(i64) -> i32 import
func @f(i64, i64) -> i64 export {{
block0(v0: i64, v9: i64):
  v1 = iconst.i32 0
  store v1, v0+0
  v2 = call @__forge_a64_{prefix}_39400000_Dn(v0)
  store v1, v0+4
  v3 = uext.i64 v2
  return v3
}}",
        ));
        let raw_at = w.iter().position(|&w| w & 0xffc0_0000 == 0x3940_0000).expect("the raw load");
        let first_store = w.iter().position(|&w| zero_store_bytes(w).is_some()).unwrap();
        assert!(first_store < raw_at, "{prefix}: {w:08x?}");
        if let Some((r, buf)) = on_buffer(&w, 0) {
            assert_eq!((r, buf), (0, zeroed(0..8)), "{prefix}");
        }
    }
}

#[test]
fn zero_stores_do_not_move_past_a_store_that_may_alias() {
    // `q` may be `p`: its byte must land between the zero stores.
    let store = "  v5 = iconst.i8 85\n  store v5, v9\n";
    let w = stores("i8", 0, 1, 4, "", (2, store), "");
    assert_eq!(zero_stores(&w), vec![2, 2], "{w:08x?}");
    for q in [0, 1, 2, 5] {
        if let Some((_, buf)) = on_buffer(&w, q) {
            // (Bytes 2 and 3 are cleared after the byte lands.)
            let mut want = zeroed(0..4);
            if !(2..4).contains(&q) {
                want[q as usize] = 0x55;
            }
            assert_eq!(buf, want, "q = p + {q}");
        }
    }
}

#[test]
fn zero_bytes_of_a_stack_buffer_are_one_store() {
    let mut body = String::from("  ss0 = slot 8 align 1\nblock0(v0: i64, v9: i64):\n  v1 = iconst.i8 0\n  v2 = stack_addr ss0\n  v3 = iconst.i64 -1\n  store v3, v2\n");
    for k in 1..7 {
        body.push_str(&format!("  store v1, v2+{k}\n"));
    }
    body.push_str("  v4 = load.i64 v2\n  return v4\n");
    let w = compile(&format!("func @f(i64, i64) -> i64 export {{\n{body}}}"));
    // Bytes 1..7 of the slot (aligned to 8 for its 8-byte store): a byte,
    // two halfwords and a byte, each at a multiple of its size.
    let z = zero_stores(&w);
    assert_eq!(z, vec![1, 2, 2, 1], "{w:08x?}");
    run(&w, [([0, 0, 0, 0], 0xff00_0000_0000_00ff)]);
}

/// `x & mask`, branched on, and returned when the bit is set (so the `and`
/// stays).
fn bit_branch(mask: u64, cmp: bool) -> Vec<u32> {
    let test = if cmp { "  v8 = iconst.i64 0\n  v9 = icmp ne v2, v8\n  brif v9, block1, block2" } else { "  brif v2, block1, block2" };
    compile(&format!(
        "func @f(i64) -> i64 export {{
block0(v0: i64):
  v1 = iconst.i64 {}
  v2 = band v0, v1
{test}
block1:
  return v2
block2:
  v3 = iconst.i64 7
  return v3
}}",
        mask as i64
    ))
}

#[test]
fn a_one_bit_and_that_stays_is_tested_at_its_source() {
    for cmp in [false, true] {
        for bit in [0, 4, 31, 32, 63] {
            let mask = 1u64 << bit;
            let w = bit_branch(mask, cmp);
            assert_eq!((count(&w, is_tbz), count(&w, is_cbz)), (1, 0), "{bit}: {w:08x?}");
            run(&w, bytes().into_iter().chain([mask, !mask]).map(|x| ([x, 0, 0, 0], if x & mask != 0 { x & mask } else { 7 })));
        }
    }
}

#[test]
fn a_wider_mask_keeps_its_and_and_cbz() {
    let w = bit_branch(0x18, false);
    assert_eq!((count(&w, is_tbz), count(&w, is_cbz), count(&w, is_and_imm)), (0, 1, 1), "{w:08x?}");
    run(&w, [([0x10, 0, 0, 0], 0x10), ([0x7, 0, 0, 0], 7), ([0x18, 0, 0, 0], 0x18)]);
}

#[test]
fn a_narrow_and_with_a_truncated_wide_mask_is_clean() {
    // The mask `trunc.i8 0x10005` shares the register of the wide constant
    // (hoisted out of the loop); 5 is no logical immediate, so the `and`
    // takes a register, which must hold 5, not 0x10005: bit 16 of the
    // result would survive the `uext` the clean `and` makes free.
    let w = compile(
        "func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 65541
  v3 = trunc.i8 v2
  v4 = iconst.i64 0
  jump block1(v4)
block1(v5: i64):
  v6 = trunc.i8 v0
  v7 = band v6, v3
  v8 = iconst.i8 0
  v9 = icmp ne v1, v4
  v10 = select v9, v7, v8
  v11 = uext.i64 v10
  v12 = iconst.i64 1
  v13 = iadd v5, v12
  v14 = iconst.i64 3
  v15 = icmp ult v13, v14
  brif v15, block1(v13), block2
block2:
  return v11
}",
    );
    run(&w, [([0x10005, 1, 0, 0], 5), ([0x10005, 0, 0, 0], 0), ([0xffff_ffff, 1, 0, 0], 5), ([0x1_0002, 1, 0, 0], 0)]);
}

#[test]
fn a_narrow_bic_or_shifted_and_with_a_truncated_wide_mask_is_clean() {
    // As above, with the other operand fused: `bic` of a `bnot` and the
    // shifted-register `and` of an `ishl` must take the clean mask too.
    for ty in ["i8", "i16"] {
        let tmask: u64 = if ty == "i8" { 0xff } else { 0xffff };
        for shl in [false, true] {
            for swap in [false, true] {
                let other = if shl { format!("v19 = iconst.{ty} 1\n  v20 = ishl v6, v19") } else { format!("v20 = bnot.{ty} v6") };
                let (l, r) = if swap { ("v3", "v20") } else { ("v20", "v3") };
                let w = compile(&format!(
                    "func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  v2 = iconst.i64 65541
  v3 = trunc.{ty} v2
  v4 = iconst.i64 0
  jump block1(v4)
block1(v5: i64):
  v6 = trunc.{ty} v0
  {other}
  v7 = band {l}, {r}
  v8 = iconst.{ty} 0
  v9 = icmp ne v1, v4
  v10 = select v9, v7, v8
  v11 = uext.i64 v10
  v12 = iconst.i64 1
  v13 = iadd v5, v12
  v14 = iconst.i64 3
  v15 = icmp ult v13, v14
  brif v15, block1(v13), block2
block2:
  return v11
}}"
                ));
                let model = |x: u64| (if shl { x << 1 } else { !x }) & tmask & 5;
                let inputs = [0, 1, 2, 0x8002, 0xffff, 0x1_0002, u64::MAX];
                if shl {
                    assert_eq!(model(0x8002), 4);
                } else {
                    assert_eq!(model(0), 5);
                }
                run(&w, inputs.iter().flat_map(|&x| [([x, 1, 0, 0], model(x)), ([x, 0, 0, 0], 0)]));
            }
        }
    }
}

/// The target of the branch at `w[k]` (`tbz`/`tbnz`, `b`), as an index.
fn branch_target(w: &[u32], k: usize) -> usize {
    let x = w[k];
    let off = if is_tbz(x) {
        (((x >> 5) & 0x3fff) as i32) << 18 >> 18
    } else {
        assert_eq!(x & 0xfc00_0000, 0x1400_0000, "not a b: {x:08x}");
        ((x & 0x03ff_ffff) as i32) << 6 >> 6
    };
    (k as i64 + off as i64) as usize
}

#[test]
fn a_bit_test_beyond_32_kib_still_reaches() {
    // 9000 additions between the test and its target: `tbnz` reaches
    // ±32 KiB, so the emitter inverts it around a `b`.
    let mut body = String::from("  v1 = iconst.i64 16\n  v2 = band v0, v1\n  brif v2, block2, block1\nblock1:\n  v3 = iconst.i64 3\n");
    let mut last = 0;
    for k in 0..9000 {
        let v = 10 + k;
        let prev = if k == 0 { "v0".to_string() } else { format!("v{}", v - 1) };
        body.push_str(&format!("  v{v} = iadd {prev}, v3\n"));
        last = v;
    }
    body.push_str(&format!("  return v{last}\nblock2:\n  return v2\n"));
    let w = compile(&format!("func @f(i64) -> i64 export {{\nblock0(v0: i64):\n{body}}}"));
    assert!(w.len() > 9000, "{}", w.len());
    assert_eq!(count(&w, is_cbz), 0);
    // `tbz x0, #4, over; b block2; over:` - bit 4 clear skips the `b`, set
    // takes it to the far block (which returns the `and`).
    let k = w.iter().position(|&x| is_tbz(x)).expect("a tbz");
    let t = w[k];
    assert_eq!((t >> 24) & 1, 0, "inverted to tbz: {t:08x}");
    assert_eq!(((t >> 31) << 5) | ((t >> 19) & 31), 4, "bit 4: {t:08x}");
    assert_eq!(branch_target(&w, k), k + 2, "{t:08x}");
    let far = branch_target(&w, k + 1);
    assert!(far > k + 9000 && far < w.len(), "{far} of {}", w.len());
    run(&w, [([0x10, 0, 0, 0], 0x10), ([0x3f, 0, 0, 0], 0x10), ([0x2f, 0, 0, 0], 0x2f + 3 * 9000)]);
}

#[test]
fn a_bit_test_next_to_flag_readers_computes_the_same() {
    // The `and` feeds a branch and a select on a compare of it (which reads
    // the flags): both see the bit.
    let w = compile(
        "func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 4
  v4 = band v0, v3
  v5 = iconst.i64 0
  v6 = icmp eq v4, v5
  v7 = select v6, v1, v2
  brif v4, block1, block2
block1:
  v8 = iadd v7, v4
  return v8
block2:
  return v7
}",
    );
    run(&w, bytes().into_iter().map(|x| ([x, 100, 200, 0], if x & 4 != 0 { 204 } else { 100 })));
}

#[test]
fn large_function_with_far_tbz_still_fuses_ccmp_and_executes() {
    // A >32 KiB function with a far `tbnz` (>32 KiB to block_far) AND a
    // `b.eq block_hit / cmp / b.lo block_hit` pair that `fuse_ccmp` folds into
    // `ccmp`: having `far_tests` non-empty must NOT disable `fuse_ccmp`!
    let mut body = String::from(
        "  v1 = iconst.i64 16
  v2 = band v0, v1
  brif v2, block_far, block_cmp1
block_cmp1:
  c1 = icmp eq v1_in, v2_in
  brif c1, block_hit, block_cmp2
block_cmp2:
  c2 = icmp ult v0, v3_in
  brif c2, block_hit, block_work
block_work:
  v3 = iconst.i64 3
",
    );
    let mut last = 0;
    for k in 0..9000 {
        let v = 10 + k;
        let prev = if k == 0 { "v0".to_string() } else { format!("v{}", v - 1) };
        body.push_str(&format!("  v{v} = iadd {prev}, v3\n"));
        last = v;
    }
    body.push_str(&format!(
        "  return v{last}\nblock_hit:\n  ret_hit = iconst.i64 777\n  return ret_hit\nblock_far:\n  return v2\n"
    ));
    let src = format!("func @f(i64, i64, i64, i64) -> i64 export {{\nblock0(v0: i64, v1_in: i64, v2_in: i64, v3_in: i64):\n{body}}}");
    let w = compile(&src);
    assert!(w.len() > 9000, "{}", w.len());
    // Far `tbz` hopped over a `b`.
    let k = w.iter().position(|&x| is_tbz(x)).expect("a far tbz hop");
    assert_eq!(branch_target(&w, k), k + 2, "expected hop at {k}: {:08x}", w[k]);
    // `ccmp` / `ccmn` must still be fused despite `!far_tests.is_empty()`!
    let is_ccmp = |x: u32| x & 0x3fe0_0c10 == 0x3a40_0000;
    assert!(w.iter().any(|&x| is_ccmp(x)), "expected fuse_ccmp to emit ccmp in >32 KiB function with far tbz");
    run(
        &w,
        [
            ([0x10, 5, 5, 100], 0x10),             // far tbz taken
            ([0x05, 5, 5, 1], 777),                // c1 true -> hit
            ([0x05, 5, 6, 100], 777),              // c1 false, c2 true -> hit
            ([0x20, 5, 6, 10], 0x20 + 3 * 9000),   // c1 false, c2 false -> work
        ],
    );
}

#[test]
fn darwin_16k_stack_frames_execute_accurately() {
    // 12 KiB + 256 B (split residual) and 32 KiB (two 16 KiB probes).
    for size in [12288u32, 12288 + 256, 16384, 32768] {
        let last = size - 8;
        let src = format!(
            "func @f(i64, i64, i64, i64) -> i64 export {{
  ss0 = slot {size} align 16
block0(v0: i64, v1: i64, v2: i64, v3: i64):
  p = stack_addr ss0
  store v0, p
  store v1, p+4096
  store v2, p+{last}
  a = load.i64 p
  b = load.i64 p+4096
  c = load.i64 p+{last}
  s1 = iadd a, b
  s2 = iadd s1, c
  return s2
}}"
        );
        let w = compile(&src);
        run(&w, [([11, 22, 33, 0], 66), ([100, (-50i64) as u64, 7, 0], 57)]);
    }
}

#[test]
fn narrow_unsigned_icmp_of_known_zext_uses_plain_cmp() {
    // Extended-register SUBS WZR, Wn, Wm, <ext> has bits 31..21 = 0b0110_1011_001 (0x6b20_0000).
    let is_subs_w_ext = |x: u32| x & 0xffe0_001f == 0x6b20_001f;
    // Shifted-register SUBS WZR, Wn, Wm has bits 31..21 = 0b0110_1011_000 (0x6b00_0000).
    let is_subs_w_reg = |x: u32| x & 0xff20_001f == 0x6b00_001f;

    // Two zero-extended narrow loads (`ldrb`): plain `cmp w, w`, no `uxtb`.
    let w_loads = compile(
        "func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  a = load.i8 v0
  b = load.i8 v1
  c = icmp eq a, b
  r = uext.i64 c
  return r
}",
    );
    assert_eq!(count(&w_loads, is_subs_w_ext), 0, "{w_loads:08x?}");
    assert_eq!(count(&w_loads, is_subs_w_reg), 1, "{w_loads:08x?}");

    // Two masked i8 values: plain `cmp w, w`, no `uxtb`, and exact runtime results.
    let w_masked = compile(
        "func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  m = iconst.i64 255
  a0 = band v0, m
  b0 = band v1, m
  a = trunc.i8 a0
  b = trunc.i8 b0
  c = icmp ult a, b
  r = uext.i64 c
  return r
}",
    );
    assert_eq!(count(&w_masked, is_subs_w_ext), 0, "{w_masked:08x?}");
    assert_eq!(count(&w_masked, is_subs_w_reg), 1, "{w_masked:08x?}");
    run(
        &w_masked,
        [
            ([0x1005, 0x2005, 0, 0], 0),
            ([0x1004, 0x2005, 0, 0], 1),
            ([0x00ff, 0x1000, 0, 0], 0),
            ([0x1000, 0x00ff, 0, 0], 1),
        ],
    );

    // Unmasked second operand still keeps extended-register `uxtb` and ignores upper bits.
    let w_unmasked = compile(
        "func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  m = iconst.i64 255
  a0 = band v0, m
  a = trunc.i8 a0
  b = trunc.i8 v1
  c = icmp eq a, b
  r = uext.i64 c
  return r
}",
    );
    assert_eq!(count(&w_unmasked, is_subs_w_ext), 1, "{w_unmasked:08x?}");
    run(
        &w_unmasked,
        [
            ([0x1042, 0x9942, 0, 0], 1),
            ([0x1042, 0x0043, 0, 0], 0),
        ],
    );
}

#[test]
fn swapped_bytes_of_a_zero_extended_halfword_are_not_extended_again() {
    let ir = |mask: u64| format!(
        "func @f(i64, i64) -> i64 export {{
block0(v0: i64, v1: i64):
  m = iconst.i64 {mask}
  a0 = band v0, m
  a = trunc.i16 a0
  b = bswap.i16 a
  r = uext.i64 b
  return r
}}"
    );
    // The bits above the halfword are clear before `rev16` and after it.
    let w = compile(&ir(0xffff));
    assert_eq!(count(&w, is_uxth), 0, "{w:08x?}");
    run(&w, [([0x1234, 0, 0, 0], 0x3412), ([0xabcd_ef01, 0, 0, 0], 0x01ef)]);
    // Here they are not.
    let w = compile(&ir(0xff_ffff));
    assert_eq!(count(&w, is_uxth), 1, "{w:08x?}");
    run(&w, [([0x1234, 0, 0, 0], 0x3412), ([0xabcd_ef01, 0, 0, 0], 0x01ef)]);
}
