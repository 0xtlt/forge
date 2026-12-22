// u128/i128 division and remainder by constant divisors: powers of two,
// negative divisors, small odd ones, values near the 64-bit boundary and
// the 128-bit extremes. Divisors that fit a sign-extended 64-bit constant
// reach the optimizer as IR operations; the others stay helper calls.

use std::hint::black_box as bb;
include!("common.rs");

macro_rules! u128_consts {
    ($a:ident, $h:ident; $($k:expr),*) => {$(
        {
            const K: u128 = $k;
            $h.add($a / K);
            $h.add($a % K);
            $h.add($a.div_euclid(K) ^ $a.rem_euclid(K).rotate_left(17));
            $h.add($a.checked_div(K).map_or(9, |v| v));
            $h.add(($a >> 1) / K ^ (($a as u64 as u128) % K) << 3);
            $h.add(($a as u64 as u128) / K ^ (($a as u32 as u128) / K) << 5);
        }
    )*};
}

macro_rules! i128_consts {
    ($a:ident, $h:ident; $($k:expr),*) => {$(
        {
            const K: i128 = $k;
            if K != -1 || $a != i128::MIN {
                $h.add(($a / K) as u128);
                $h.add(($a % K) as u128);
                $h.add(($a.div_euclid(K) ^ $a.rem_euclid(K).rotate_left(17)) as u128);
            }
            $h.add($a.wrapping_div(K) as u128 ^ ($a.wrapping_rem(K) as u128) << 1);
            $h.add($a.checked_div(K).map_or(9, |v| v as u128) ^ $a.checked_rem(K).map_or(9, |v| v as u128));
            $h.add((($a >> 1) / K) as u128 ^ ((($a as i64 as i128) % K) as u128) << 3);
            $h.add((($a as i64 as i128) / K) as u128 ^ ((($a as i32 as i128) / K) as u128) << 5);
        }
    )*};
}

#[inline(never)]
fn u128_divs(a: u128, h: &mut Hash) {
    u128_consts!(a, h; 1, 2, 3, 5, 7, 10, 16, 100, 641, 1_000_000_007, 10_000_000_000_000_000_000,
        100_000_000_000_000_000_000_000_000_000_000_000_000,
        0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0000, 0xffff_ffff_ffff_ffff, 1 << 64, (1 << 64) + 1,
        0x1_0000_0000_0000_0003, 1 << 127, (1 << 127) + 1, (1 << 127) - 1,
        0xffff_ffff_ffff_ffff_8000_0000_0000_0000, 0xffff_ffff_ffff_ffff_ffff_ffff_ffff_fff0,
        u128::MAX - 2, u128::MAX - 1, u128::MAX);
}

#[inline(never)]
fn i128_divs(a: i128, h: &mut Hash) {
    i128_consts!(a, h; 1, -1, 2, -2, 3, -3, 4, -4, 7, -7, 10, -10, 1 << 62, -(1 << 62), 1 << 63, -(1 << 63),
        i64::MAX as i128, -(i64::MAX as i128), (1 << 64) + 1, -(1 << 64), 1_000_000_007, -1_000_000_007,
        1_000_000_000_000_000_000, 1 << 126, -(1 << 126), i128::MAX, i128::MIN, i128::MIN + 1);
}

// Constant zero divisors only appear in code the checks make dead.
#[inline(never)]
fn zero_divs(a: u128, b: i128, h: &mut Hash) {
    h.add(a.checked_div(0).map_or(9, |v| v) ^ a.checked_rem(0).map_or(9, |v| v) << 1);
    h.add(b.checked_div(0).map_or(9, |v| v as u128) ^ b.checked_rem(0).map_or(9, |v| v as u128) << 1);
    h.add(b.checked_div(-1).map_or(9, |v| v as u128) ^ b.checked_rem(-1).map_or(9, |v| v as u128) << 1);
}

#[inline(never)]
fn midpoint(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) / 2) as u64
}

#[inline(never)]
fn search(v: &[u64], x: u64) -> usize {
    let (mut lo, mut hi) = (0u64, v.len() as u64);
    while lo < hi {
        let mid = ((lo as u128 + hi as u128) / 2) as u64;
        if v[mid as usize] < x { lo = mid + 1 } else { hi = mid }
    }
    lo as usize
}

fn main() {
    let v = inputs(21, 300);
    let mut extra = vec![i128::MIN as u128, (i128::MIN + 1) as u128, i64::MIN as i128 as u128, (i64::MIN as i128 - 1) as u128];
    for k in [3u128, 7, 10, 1 << 63, 1 << 64] {
        for d in [k.wrapping_mul(1 << 60), k.wrapping_mul(u64::MAX as u128)] {
            extra.extend_from_slice(&[d.wrapping_sub(1), d, d + 1, d.wrapping_neg()]);
        }
    }
    let mut hu = Hash::new("u128.const");
    let mut hi = Hash::new("i128.const");
    let mut hz = Hash::new("zero.const");
    for &a in v.iter().chain(&extra) {
        u128_divs(bb(a), &mut hu);
        i128_divs(bb(a as i128), &mut hi);
        zero_divs(bb(a), bb(a as i128), &mut hz);
    }
    drop((hu, hi, hz));
    let mut h = Hash::new("midpoint");
    let sorted: Vec<u64> = (0..1000u64).map(|i| i * 3 + (i >> 4)).collect();
    for (i, &a) in v.iter().enumerate() {
        let b = v[(i * 7) % v.len()];
        h.add(midpoint(bb(a as u64), bb(b as u64)) as u128);
        h.add(search(bb(&sorted), bb(a as u64 % 3100)) as u128);
    }
}
