// Integer torture: every width from u8 to i128, wrapping / overflowing /
// saturating / checked arithmetic, shifts and rotates by variable amounts,
// division and remainder (euclid too), bit counting, comparisons and casts.
// Inputs come at run time (black_box) and, for a few constants, at compile
// time so the optimizer's constant folding is checked too.

use std::hint::black_box as bb;
include!("common.rs");

macro_rules! int_suite {
    ($t:ty, $name:literal, $seed:expr) => {{
        const BITS: u32 = <$t>::BITS;
        let vals: Vec<$t> = inputs($seed, 120).into_iter().map(|v| v as $t).collect();
        // Extra values around the sign boundary of this width.
        let mut vals = vals;
        vals.extend_from_slice(&[<$t>::MIN, <$t>::MAX, <$t>::MIN.wrapping_add(1), <$t>::MAX.wrapping_sub(1), 0 as $t, 1 as $t, (0 as $t).wrapping_sub(1)]);
        #[inline(never)]
        fn arith(a: $t, b: $t, h: &mut Hash) {
            h.add(a.wrapping_add(b) as u128);
            h.add(a.wrapping_sub(b) as u128);
            h.add(a.wrapping_mul(b) as u128);
            let (r, o) = a.overflowing_add(b);
            h.add(r as u128 ^ (o as u128) << 1);
            let (r, o) = a.overflowing_sub(b);
            h.add(r as u128 ^ (o as u128) << 1);
            let (r, o) = a.overflowing_mul(b);
            h.add(r as u128 ^ (o as u128) << 1);
            h.add(a.saturating_add(b) as u128);
            h.add(a.saturating_sub(b) as u128);
            h.add(a.saturating_mul(b) as u128);
            h.add(a.checked_add(b).map_or(7, |v| v as u128));
            h.add(a.checked_mul(b).map_or(7, |v| v as u128));
            h.add(a.abs_diff(b) as u128);
            h.add((a < b) as u128 | ((a <= b) as u128) << 1 | ((a == b) as u128) << 2 | ((a > b) as u128) << 3 | ((a >= b) as u128) << 4);
            h.add(a.min(b) as u128);
            h.add(a.max(b) as u128);
            h.add((a & b) as u128 ^ ((a | b) as u128) << 3 ^ ((a ^ b) as u128) << 7);
            h.add(a.cmp(&b) as i8 as u128);
        }
        #[inline(never)]
        fn divs(a: $t, b: $t, h: &mut Hash) {
            h.add(a.checked_div(b).map_or(9, |v| v as u128));
            h.add(a.checked_rem(b).map_or(9, |v| v as u128));
            h.add(a.checked_div_euclid(b).map_or(9, |v| v as u128));
            h.add(a.checked_rem_euclid(b).map_or(9, |v| v as u128));
            if b != 0 {
                h.add(a.wrapping_div(b) as u128);
                h.add(a.wrapping_rem(b) as u128);
                let (q, o) = a.overflowing_div(b);
                h.add(q as u128 ^ (o as u128) << 2);
                h.add(a.wrapping_div_euclid(b) as u128);
                h.add(a.wrapping_rem_euclid(b) as u128);
                h.add(a.saturating_div(b) as u128);
            }
        }
        #[inline(never)]
        fn shifts(a: $t, s: u32, h: &mut Hash) {
            h.add(a.wrapping_shl(s) as u128);
            h.add(a.wrapping_shr(s) as u128);
            h.add(a.checked_shl(s).map_or(3, |v| v as u128));
            h.add(a.checked_shr(s).map_or(3, |v| v as u128));
            h.add(a.rotate_left(s) as u128);
            h.add(a.rotate_right(s) as u128);
            let m = s % BITS;
            h.add((a << m) as u128);
            h.add((a >> m) as u128);
            h.add(a.unbounded_shl(s) as u128);
            h.add(a.unbounded_shr(s) as u128);
        }
        #[inline(never)]
        fn unary(a: $t, h: &mut Hash) {
            h.add(a.count_ones() as u128 | (a.count_zeros() as u128) << 8 | (a.leading_zeros() as u128) << 16 | (a.trailing_zeros() as u128) << 24);
            h.add(a.leading_ones() as u128 | (a.trailing_ones() as u128) << 8);
            h.add(a.swap_bytes() as u128);
            h.add(a.reverse_bits() as u128);
            h.add(a.wrapping_neg() as u128);
            h.add(a.checked_neg().map_or(5, |v| v as u128));
            h.add(!a as u128);
            h.add(a.wrapping_pow(3) as u128);
            h.add(a.checked_pow(5).map_or(5, |v| v as u128));
            h.add(a.is_power_of_two_or_zero() as u128);
            h.add(a.checked_ilog2().map_or(200, |v| v as u128));
            h.add(a.checked_ilog10().map_or(200, |v| v as u128));
            // Casts to every width.
            h.add(a as u8 as u128 ^ (a as i8 as u128) << 1);
            h.add(a as u16 as u128 ^ (a as i16 as u128) << 1);
            h.add(a as u32 as u128 ^ (a as i32 as u128) << 1);
            h.add(a as u64 as u128 ^ (a as i64 as u128) << 1);
            h.add(a as i128 as u128);
            h.add((a as f32).to_bits() as u128 ^ ((a as f64).to_bits() as u128) << 32);
        }
        let mut ha = Hash::new(concat!($name, ".arith"));
        let mut hd = Hash::new(concat!($name, ".div"));
        let mut hs = Hash::new(concat!($name, ".shift"));
        let mut hu = Hash::new(concat!($name, ".unary"));
        for (i, &a) in vals.iter().enumerate() {
            unary(bb(a), &mut hu);
            for (j, &b) in vals.iter().enumerate() {
                if (i * 7 + j * 3) % 5 == 0 || i < 20 && j < 20 {
                    arith(bb(a), bb(b), &mut ha);
                    divs(bb(a), bb(b), &mut hd);
                }
            }
            for s in [0u32, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 100, 127, 128, 129, 255, BITS - 1, BITS, BITS + 1, u32::MAX] {
                shifts(bb(a), bb(s), &mut hs);
            }
        }
    }};
}

trait PowTwo {
    fn is_power_of_two_or_zero(self) -> bool;
}
macro_rules! pow_two {
    ($($t:ty),*) => {$(
        impl PowTwo for $t {
            #[inline]
            fn is_power_of_two_or_zero(self) -> bool {
                self & self.wrapping_sub(1) == 0
            }
        }
    )*};
}
pow_two!(u8, i8, u16, i16, u32, i32, u64, i64, u128, i128, usize, isize);

// Compile-time-known operands: the optimizer folds these.
macro_rules! fold_inner {
    ($h:ident, $t:ty, $a:expr; $($b:expr),*) => {$(
        {
            let a: $t = $a as $t;
            let b: $t = $b as $t;
            $h.add(a.wrapping_mul(b) as u128);
            $h.add(a.wrapping_add(b) as u128 ^ (a.wrapping_sub(b) as u128) << 1);
            $h.add(a.checked_div(b).map_or(1, |v| v as u128));
            $h.add(a.checked_rem(b).map_or(1, |v| v as u128));
            $h.add(a.wrapping_shl(b as u32) as u128 ^ (a.wrapping_shr(b as u32) as u128) << 1);
            $h.add(a.rotate_left(b as u32) as u128);
            $h.add(a.saturating_add(b) as u128 ^ (a.saturating_sub(b) as u128) << 2);
            $h.add((a < b) as u128 | ((a == b) as u128) << 1);
        }
    )*};
}
macro_rules! fold_cross {
    ($h:ident, $t:ty; [$($a:expr),*]; $rhs:tt) => {$(
        fold_cross!(@one $h, $t, $a; $rhs);
    )*};
    (@one $h:ident, $t:ty, $a:expr; [$($b:expr),*]) => {
        fold_inner!($h, $t, $a; $($b),*);
    };
}

#[inline(never)]
fn folds() {
    let mut h = Hash::new("fold.i128");
    fold_cross!(h, i128; [0, 1, -1, 63, 64, 127, i128::MIN, i128::MAX, -12345678901234567890123i128]; [0, 1, -1, 3, 64, 65, -7, i128::MIN, i128::MAX]);
    drop(h);
    let mut h = Hash::new("fold.u128");
    fold_cross!(h, u128; [0, 1, u128::MAX, 1u128 << 64, (1u128 << 64) - 1, 0xdead_beef_cafe_f00d_1234_5678_9abc_def0u128]; [0, 1, 2, 63, 64, 127, u128::MAX, 1u128 << 64, 10]);
    drop(h);
    let mut h = Hash::new("fold.i64");
    fold_cross!(h, i64; [0, 1, -1, i64::MIN, i64::MAX, -77, 1099511627776]; [0, 1, -1, 3, 63, 64, -9, i64::MIN]);
    drop(h);
    let mut h = Hash::new("fold.i8");
    fold_cross!(h, i8; [0, 1, -1, -128, 127, -77, 33]; [0, 1, -1, 3, 7, 8, 9, -128]);
    drop(h);
    let mut h = Hash::new("fold.u16");
    fold_cross!(h, u16; [0, 1, 0xffff, 0x8000, 0x7fff, 77]; [0, 1, 2, 15, 16, 17, 0xffff, 0x8000]);
}

// Widening multiplies and the 64x64->128 idioms backends pattern-match.
#[inline(never)]
fn mulhi(a: u64, b: u64) -> (u64, u64, i64) {
    let w = a as u128 * b as u128;
    let s = (a as i64 as i128) * (b as i64 as i128);
    ((w >> 64) as u64, w as u64, (s >> 64) as i64)
}

// Mixed-width i128 expressions the legalizer splits into halves.
#[inline(never)]
fn i128_mix(a: i128, b: i128, c: u32) -> u128 {
    let x = (a >> (c & 127)) ^ (b << (c.wrapping_mul(3) & 127));
    let y = ((a as u128) >> (c & 127)) as i128;
    let z = if a < b { a.wrapping_sub(b) } else { b.wrapping_sub(a) };
    let q = if b != 0 && !(a == i128::MIN && b == -1) { a / b + a % b } else { 0 };
    (x ^ y ^ z ^ q) as u128 ^ ((a as u128) < (b as u128)) as u128
}

#[inline(never)]
fn u128_cmp_chain(a: u128, b: u128) -> u32 {
    let mut r = 0u32;
    if a < b { r |= 1 }
    if a as i128 <= b as i128 { r |= 2 }
    if a == b { r |= 4 }
    if a > b >> 1 { r |= 8 }
    if a.wrapping_add(1) == 0 { r |= 16 }
    if (a as i128) < 0 { r |= 32 }
    if a >> 64 == b >> 64 { r |= 64 }
    r
}

fn main() {
    int_suite!(u8, "u8", 1);
    int_suite!(i8, "i8", 2);
    int_suite!(u16, "u16", 3);
    int_suite!(i16, "i16", 4);
    int_suite!(u32, "u32", 5);
    int_suite!(i32, "i32", 6);
    int_suite!(u64, "u64", 7);
    int_suite!(i64, "i64", 8);
    int_suite!(u128, "u128", 9);
    int_suite!(i128, "i128", 10);
    int_suite!(usize, "usize", 11);
    int_suite!(isize, "isize", 12);
    folds();
    let v = inputs(13, 200);
    let mut h = Hash::new("mulhi");
    for &a in &v {
        for &b in v.iter().step_by(7) {
            let (x, y, z) = mulhi(bb(a as u64), bb(b as u64));
            h.add(x as u128 | (y as u128) << 64);
            h.add(z as u128);
        }
    }
    drop(h);
    let mut h = Hash::new("i128_mix");
    for (i, &a) in v.iter().enumerate() {
        for &b in v.iter().skip(i % 5).step_by(5) {
            h.add(i128_mix(bb(a as i128), bb(b as i128), bb((a ^ b) as u32)));
            h.add(u128_cmp_chain(bb(a), bb(b)) as u128);
        }
    }
}
