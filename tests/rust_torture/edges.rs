// Branches with a rare side that passes other values to the block they
// join: the moves of each edge stay on it wherever its block is placed
// (built with a profile, the rare edge leaves the fall-through). Swaps,
// rotations, loop exits, early returns, calls and switches.

use std::hint::black_box as bb;
include!("common.rs");

#[inline(never)]
fn swap_join(a: u64, b: u64, rare: bool) -> u64 {
    let (x, y) = if rare { (b, a) } else { (a.wrapping_add(1), b) };
    x.wrapping_mul(3) ^ y.rotate_left(7)
}

#[inline(never)]
fn rotate3(mut a: u64, mut b: u64, mut c: u64, n: u64) -> u64 {
    for i in 0..n {
        if i % 61 == 60 {
            (a, b, c) = (c, a, b);
        } else {
            a = a.wrapping_add(b ^ c);
        }
        b = b.wrapping_mul(5).wrapping_add(i);
    }
    a ^ b.rotate_left(13) ^ c.rotate_left(29)
}

#[inline(never)]
fn early(v: &[u64], k: u64) -> u64 {
    let mut acc = k;
    let mut prev = 0u64;
    for &x in v {
        if x % 97 == 3 {
            return acc.wrapping_sub(prev) ^ x;
        }
        if x & 0xff == 7 {
            (acc, prev) = (prev, acc ^ x);
            continue;
        }
        prev = acc;
        acc = acc.wrapping_mul(31).wrapping_add(x);
    }
    acc ^ prev
}

#[inline(never)]
fn slow(a: u64, b: u64) -> u64 {
    bb(a.rotate_right(3) ^ b)
}

#[inline(never)]
fn calls(v: &[u64]) -> u64 {
    let (mut s, mut t) = (1u64, 2u64);
    for &x in v {
        if x % 41 == 0 {
            let r = slow(t, s);
            (s, t) = (r, s);
        } else {
            s = s.wrapping_add(x);
            t ^= s;
        }
    }
    s.wrapping_mul(t | 1)
}

#[inline(never)]
fn switch_join(v: &[u64]) -> u64 {
    let (mut a, mut b) = (0u64, 0u64);
    for &x in v {
        let (p, q) = match x % 13 {
            0 => (b, a),
            1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 => (a.wrapping_add(x), b),
            9 => (a ^ b, x),
            _ => (a, b.wrapping_add(1)),
        };
        a = p;
        b = q.wrapping_add(p >> 3);
    }
    a ^ b
}

#[inline(never)]
fn chain(x: u64, y: u64) -> i64 {
    let (mut a, mut b) = (x as i64, y as i64);
    if x < y {
        let t = a.wrapping_add(b);
        if (t as u64) < 7 {
            (a, b) = (b, t);
        } else if t == a {
            return t.wrapping_mul(a);
        } else {
            return t ^ b;
        }
    }
    a.wrapping_sub(b)
}

fn data(rng: &mut Rng, n: usize, skew: u64) -> Vec<u64> {
    (0..n).map(|_| {
        let v = rng.next();
        if v % skew == 0 { v } else { v & 0xffff_ff00 | 0x10 }
    }).collect()
}

fn main() {
    let mut rng = Rng::new(0x0ed9e);
    {
        let mut h = Hash::new("swap_join");
        for i in 0..20000u64 {
            let (a, b) = (rng.next(), rng.next());
            h.add(swap_join(bb(a), bb(b), bb(i % 50 == 49)) as u128);
        }
    }
    {
        let mut h = Hash::new("rotate3");
        for n in [0u64, 1, 60, 61, 62, 200, 5000] {
            h.add(rotate3(bb(rng.next()), bb(rng.next()), bb(rng.next()), bb(n)) as u128);
        }
    }
    {
        let mut h = Hash::new("early");
        for skew in [1u64, 3, 50, 1000] {
            let v = data(&mut rng, 3000, skew);
            for k in 0..20u64 {
                h.add(early(bb(&v[(k as usize * 7)..]), bb(k)) as u128);
            }
        }
    }
    {
        let mut h = Hash::new("calls");
        for skew in [1u64, 7, 100] {
            let v = data(&mut rng, 4000, skew);
            h.add(calls(bb(&v)) as u128);
        }
    }
    {
        let mut h = Hash::new("switch_join");
        for skew in [1u64, 5, 300] {
            let v = data(&mut rng, 4000, skew);
            h.add(switch_join(bb(&v)) as u128);
        }
    }
    {
        let mut h = Hash::new("chain");
        let small = [0u64, 1, 2, 3, 6, 7, 8, u64::MAX, 1 << 63];
        for &x in &small {
            for &y in &small {
                h.add(chain(bb(x), bb(y)) as u128);
            }
        }
        for _ in 0..20000 {
            let (x, y) = (rng.next() >> (rng.next() % 64), rng.next() >> (rng.next() % 64));
            h.add(chain(bb(x), bb(y)) as u128);
        }
    }
}
