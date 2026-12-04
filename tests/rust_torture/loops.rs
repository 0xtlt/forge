// Loop torture: nested loops with several exits, labeled break/continue,
// loop-carried values, accumulators behind `&mut` (scalar promotion),
// reductions the vectorizer takes over every length and alignment (tails),
// overlapping copies, aliasing through raw pointers, reversed and strided
// iteration.

use std::hint::black_box as bb;
include!("common.rs");

#[inline(never)]
fn multi_exit(xs: &[i32], stop: i32, skip: i32) -> (usize, i64) {
    let mut s = 0i64;
    let mut i = 0;
    'outer: while i < xs.len() {
        let x = xs[i];
        i += 1;
        if x == skip {
            continue;
        }
        if x == stop {
            break;
        }
        for k in 0..(x.unsigned_abs() % 5) {
            if k as i32 == x % 3 {
                continue 'outer;
            }
            s += k as i64 * x as i64;
            if s > 1 << 40 {
                break 'outer;
            }
        }
        s ^= x as i64;
    }
    (i, s)
}

// Accumulators through `&mut`: promoted to registers by `promote`.
#[inline(never)]
fn acc_mut(acc: &mut u64, n: &mut u32, xs: &[u64]) {
    for &x in xs {
        *acc = acc.wrapping_mul(31) ^ x;
        if x & 3 == 0 {
            *n += 1;
        }
    }
}

// The same location stored on only some paths, and loaded before a store.
#[inline(never)]
fn acc_partial(acc: &mut i64, xs: &[i64]) -> i64 {
    let mut seen = 0;
    for &x in xs {
        seen += *acc;
        if x > 0 {
            *acc += x;
        }
        if x == 7 {
            break;
        }
    }
    seen
}

// Two `&mut` that may be the same memory (raw pointers).
#[inline(never)]
unsafe fn maybe_alias(a: *mut u32, b: *mut u32, n: u32) -> u32 {
    unsafe {
        for i in 0..n {
            *a = a.read().wrapping_add(i);
            *b = b.read().wrapping_mul(3) ^ i;
        }
        *a ^ *b
    }
}

#[inline(never)]
fn sum_u8(xs: &[u8]) -> u32 {
    xs.iter().map(|&x| x as u32).sum()
}
#[inline(never)]
fn sum_i16(xs: &[i16]) -> i32 {
    xs.iter().map(|&x| x as i32).fold(0i32, |a, b| a.wrapping_add(b))
}
#[inline(never)]
fn dot(a: &[i32], b: &[i32]) -> i64 {
    a.iter().zip(b).fold(0i64, |s, (&x, &y)| s.wrapping_add(x as i64 * y as i64))
}
#[inline(never)]
fn minmax(xs: &[i32]) -> (i32, i32) {
    xs.iter().fold((i32::MAX, i32::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)))
}
#[inline(never)]
fn fsum(xs: &[f32]) -> f32 {
    let mut s = 0.0;
    for &x in xs {
        s += x;
    }
    s
}
#[inline(never)]
fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}
#[inline(never)]
fn xor_into(dst: &mut [u8], src: &[u8]) {
    for i in 0..dst.len().min(src.len()) {
        dst[i] ^= src[i].wrapping_add(i as u8);
    }
}
#[inline(never)]
fn count_eq(xs: &[u16], v: u16) -> usize {
    xs.iter().filter(|&&x| x == v).count()
}
#[inline(never)]
fn prefix(xs: &mut [u64]) {
    for i in 1..xs.len() {
        xs[i] = xs[i].wrapping_add(xs[i - 1]);
    }
}
#[inline(never)]
fn rev_strided(xs: &[u32], step: usize) -> u64 {
    let mut h = 0u64;
    let mut i = xs.len();
    while i >= step && step > 0 {
        i -= step;
        h = h.wrapping_mul(1_000_003).wrapping_add(xs[i] as u64);
    }
    h
}
// Overlapping in-place shift (memmove semantics) by hand.
#[inline(never)]
unsafe fn shift_overlap(p: *mut u8, len: usize, by: usize, forward: bool) {
    unsafe {
        if forward {
            for i in (0..len).rev() {
                *p.add(i + by) = *p.add(i);
            }
        } else {
            for i in 0..len {
                *p.add(i) = *p.add(i + by);
            }
        }
    }
}
#[inline(never)]
fn find_first(xs: &[i64], pred: i64) -> Option<usize> {
    xs.iter().position(|&x| x > pred && x % 3 == 0)
}
#[inline(never)]
fn nested_tri(n: u32) -> u64 {
    let mut s = 0u64;
    for i in 0..n {
        for j in i..n {
            for k in 0..(j - i) {
                s = s.wrapping_add((i * 7 + j * 3 + k) as u64);
                if k > 50 {
                    break;
                }
            }
        }
    }
    s
}
#[inline(never)]
fn collatz_max(limit: u64) -> (u64, u32) {
    let mut best = (0, 0);
    for start in 1..limit {
        let mut x = start;
        let mut n = 0u32;
        while x != 1 {
            x = if x % 2 == 0 { x / 2 } else { 3 * x + 1 };
            n += 1;
        }
        if n > best.1 {
            best = (start, n);
        }
    }
    best
}
// Loop with an i128 induction variable and a down-counting u8 loop that
// wraps through zero.
#[inline(never)]
fn wide_iv(a: i128, n: u32) -> i128 {
    let mut s = 0i128;
    let mut i = a;
    for _ in 0..n {
        s = s.wrapping_add(i ^ (i >> 3));
        i = i.wrapping_add(0x1_0000_0001);
    }
    s
}
#[inline(never)]
fn wrap_u8(start: u8, n: u32) -> u32 {
    let mut x = start;
    let mut s = 0u32;
    for _ in 0..n {
        x = x.wrapping_sub(1);
        s = s.wrapping_mul(3).wrapping_add(x as u32);
    }
    s
}

fn main() {
    let mut r = Rng::new(31);
    let big: Vec<u64> = (0..1100).map(|_| r.next()).collect();
    let mut h = Hash::new("multi_exit");
    let xs: Vec<i32> = big.iter().map(|&x| (x % 41) as i32 - 20).collect();
    for stop in -21..21 {
        for skip in [-3, 0, 5] {
            let (i, s) = multi_exit(bb(&xs[..300]), bb(stop), bb(skip));
            h.add(i as u128 ^ (s as u128) << 64);
        }
    }
    drop(h);
    let mut h = Hash::new("promote");
    for len in 0..70 {
        let (mut a, mut n) = (len as u64, 0u32);
        acc_mut(&mut a, &mut n, bb(&big[..len]));
        h.add(a as u128 ^ (n as u128) << 64);
        let mut acc = -(len as i64);
        let ys: Vec<i64> = big[..len].iter().map(|&x| (x % 17) as i64 - 8).collect();
        let s = acc_partial(&mut acc, bb(&ys));
        h.add(s as u128 ^ (acc as u128) << 64);
        let mut a = 5u32;
        let mut b = 9u32;
        h.add(unsafe { maybe_alias(&mut a, &mut b, bb(len as u32)) } as u128 ^ (a as u128) << 32 ^ (b as u128) << 64);
        let mut c = 5u32;
        let pc: *mut u32 = &mut c;
        h.add(unsafe { maybe_alias(pc, pc, bb(len as u32)) } as u128 ^ (c as u128) << 32);
    }
    drop(h);
    let bytes: Vec<u8> = big.iter().map(|&x| x as u8).collect();
    let i16s: Vec<i16> = big.iter().map(|&x| x as i16).collect();
    let i32s: Vec<i32> = big.iter().map(|&x| (x >> 7) as i32).collect();
    let f32s: Vec<f32> = big.iter().map(|&x| (x % 1000) as f32 / 7.0 - 50.0).collect();
    let f64s: Vec<f64> = big.iter().map(|&x| (x % 100_000) as f64 * 0.001).collect();
    let u16s: Vec<u16> = big.iter().map(|&x| (x % 5) as u16).collect();
    let mut h = Hash::new("vector");
    // Every start offset (alignment) and length up to past several vector widths.
    for off in 0..17 {
        for len in (0..80).chain([127, 128, 129, 255, 256, 257, 1000]) {
            if off + len > 1080 {
                continue;
            }
            let e = off + len;
            h.add(sum_u8(bb(&bytes[off..e])) as u128);
            h.add(sum_i16(bb(&i16s[off..e])) as u32 as u128);
            h.add(dot(bb(&i32s[off..e]), bb(&i32s[..len])) as u128);
            let (lo, hi) = minmax(bb(&i32s[off..e]));
            h.add(lo as u32 as u128 | (hi as u32 as u128) << 32);
            h.add(fsum(bb(&f32s[off..e])).to_bits() as u128);
            h.add(count_eq(bb(&u16s[off..e]), bb(2)) as u128);
            h.add(find_first(bb(&big.iter().map(|&x| x as i64).collect::<Vec<_>>()[off..e]), bb(i64::MAX / 2)).map_or(999, |p| p as u128));
            let mut y = f64s[..len].to_vec();
            axpy(bb(&mut y), bb(1.5), bb(&f64s[off..e]));
            for v in &y {
                h.add(v.to_bits() as u128);
            }
            let mut d = bytes[..len].to_vec();
            xor_into(bb(&mut d), bb(&bytes[off..e]));
            h.add(sum_u8(&d) as u128 ^ (d.iter().fold(0u64, |a, &b| a.wrapping_mul(257) ^ b as u64) as u128) << 32);
        }
    }
    drop(h);
    let mut h = Hash::new("carried");
    for len in [0usize, 1, 2, 3, 15, 16, 17, 100] {
        let mut p = big[..len].to_vec();
        prefix(bb(&mut p));
        h.add(p.last().copied().unwrap_or(0) as u128 ^ p.iter().fold(0u128, |a, &b| a.wrapping_mul(3) ^ b as u128));
        for step in 1..5 {
            h.add(rev_strided(bb(&i32s.iter().map(|&x| x as u32).collect::<Vec<_>>()[..len]), bb(step)) as u128);
        }
    }
    drop(h);
    let mut h = Hash::new("overlap");
    for by in 0..9 {
        for len in [0usize, 1, 7, 8, 15, 16, 31, 33, 64] {
            let mut buf = bytes[..len + by].to_vec();
            unsafe { shift_overlap(bb(buf.as_mut_ptr()), len, by, true) };
            h.add(buf.iter().fold(0u128, |a, &b| a.wrapping_mul(131) ^ b as u128));
            let mut buf = bytes[..len + by].to_vec();
            unsafe { shift_overlap(bb(buf.as_mut_ptr()), len, by, false) };
            h.add(buf.iter().fold(0u128, |a, &b| a.wrapping_mul(131) ^ b as u128));
            let mut buf = bytes[..len + by].to_vec();
            buf.copy_within(by.., 0);
            h.add(buf.iter().fold(0u128, |a, &b| a.wrapping_mul(131) ^ b as u128));
        }
    }
    drop(h);
    let mut h = Hash::new("nested");
    for n in 0..40 {
        h.add(nested_tri(bb(n)) as u128);
        h.add(wide_iv(bb(-(n as i128) << 70), bb(n * 3)) as u128);
        h.add(wrap_u8(bb(n as u8), bb(n * 20)) as u128);
    }
    let (s, n) = collatz_max(bb(3000));
    h.add(s as u128 ^ (n as u128) << 64);
}
