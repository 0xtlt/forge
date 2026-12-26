// Read-only fast paths with a slow side that needs many of their values or
// a stack address: with a profile (FORGE_PGO_USE), `fastpath` turns each way
// into the slow side into a call of a full copy of the function with its own
// arguments, which reads everything again. The slow sides here use many
// loaded values, a local's address, two return registers, a panic caught by
// `catch_unwind`, recursion and several ways out; most entries take the
// fast way so that a training run of this program makes them split.

use std::hint::black_box as bb;
include!("common.rs");

#[derive(Clone, Copy)]
pub struct Table {
    keys: [u64; 8],
    vals: [u64; 8],
    tag: u32,
}

#[inline(never)]
fn work(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, out: &mut u64) -> u64 {
    *out = out.wrapping_mul(31) ^ a ^ g;
    a.wrapping_mul(3) ^ b.rotate_left(5) ^ c.wrapping_add(d) ^ e.wrapping_sub(f) ^ *out
}

fn fold(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64) -> u64 {
    (a ^ b.rotate_left(1) ^ c.rotate_left(2) ^ d.rotate_left(3) ^ e.rotate_left(4) ^ f.rotate_left(5) ^ g.rotate_left(6)) & 63
}

// One way out, seven loaded values and a local's address handed over.
#[inline(never)]
fn lookup(t: &Table, k: u64) -> u64 {
    let [a, b, c, d, e, f, g, _] = t.keys;
    if fold(a, b, c, d, e, f, g) == k {
        return t.vals[0];
    }
    let mut local = bb(t.vals[1]);
    let r = work(a, b, c, d, e, f, g, &mut local);
    r.wrapping_add(local).wrapping_add(a)
}

// Two return registers.
#[inline(never)]
fn lookup_pair(t: &Table, k: u64) -> (u64, u64) {
    let [a, b, c, d, e, f, g, h] = t.keys;
    if fold(a, b, c, d, e, f, g) == k {
        return (t.vals[0], t.vals[1]);
    }
    let mut local = h;
    let r = work(a, b, c, d, e, f, g, &mut local);
    (r, local ^ b)
}

// Several ways out of the kept part, each to its own slow block.
#[inline(never)]
fn lookup_multi(t: &Table, k: u64) -> u64 {
    let [a, b, c, d, e, f, g, h] = t.keys;
    if fold(a, b, c, d, e, f, g) == k {
        return t.vals[0];
    }
    if b == k {
        return t.vals[1] ^ c;
    }
    if t.tag & 1 == 0 {
        let mut local = d;
        return work(a, b, c, d, e, f, g, &mut local) ^ local;
    }
    if h > k {
        let mut local = e;
        return work(h, g, f, e, d, c, b, &mut local).wrapping_sub(local);
    }
    let mut local = f;
    work(b, c, d, e, f, g, h, &mut local).wrapping_add(local) ^ a
}

// A loop in the kept part: the scan runs again on the slow way.
#[inline(never)]
fn scan(t: &Table, k: u64) -> u64 {
    for i in 0..8 {
        if t.keys[i] == k {
            return t.vals[i];
        }
    }
    let [a, b, c, d, e, f, g, _] = t.keys;
    let mut local = k;
    work(a, b, c, d, e, f, g, &mut local) ^ local
}

// The slow side panics for some keys: the unwind goes through the copy
// and the first half to the caller's `catch_unwind`.
#[inline(never)]
fn checked(t: &Table, k: u64) -> u64 {
    let [a, b, c, d, e, f, g, _] = t.keys;
    if fold(a, b, c, d, e, f, g) == k {
        return t.vals[2];
    }
    let mut local = c;
    let r = work(a, b, c, d, e, f, g, &mut local);
    if r % 7 == 0 {
        panic!("checked {k}");
    }
    let i = (r % 9) as usize;
    r ^ t.vals[i.min(7)] ^ local
}

// Recursion through the slow side.
#[inline(never)]
fn depth(t: &Table, k: u64, n: u32) -> u64 {
    let [a, b, c, d, e, f, g, _] = t.keys;
    if fold(a, b, c, d, e, f, g) == k || n == 0 {
        return t.vals[3] ^ n as u64;
    }
    let mut local = d ^ n as u64;
    let r = work(a, b, c, d, e, f, g, &mut local);
    depth(t, k.wrapping_add(1), n - 1).wrapping_add(r ^ local)
}

// A large struct returned through a hidden pointer: every return writes it.
#[derive(Clone, Copy)]
pub struct Big([u64; 12]);

#[inline(never)]
fn lookup_big(t: &Table, k: u64) -> Big {
    let [a, b, c, d, e, f, g, _] = t.keys;
    if fold(a, b, c, d, e, f, g) == k {
        return Big([t.vals[0]; 12]);
    }
    let mut local = g;
    let r = work(a, b, c, d, e, f, g, &mut local);
    let mut o = [0u64; 12];
    for (i, x) in o.iter_mut().enumerate() {
        *x = r.rotate_left(i as u32) ^ local;
    }
    Big(o)
}

fn table(r: &mut Rng) -> Table {
    let mut t = Table { keys: [0; 8], vals: [0; 8], tag: r.next() as u32 };
    for i in 0..8 {
        t.keys[i] = r.next() % 64;
        t.vals[i] = r.next();
    }
    t
}

// Nine in ten keys take the fast way of most functions.
fn key(r: &mut Rng, t: &Table) -> u64 {
    let [a, b, c, d, e, f, g, _] = t.keys;
    match r.next() % 20 {
        0 => r.next() % 64,
        1 => t.keys[1],
        _ => fold(a, b, c, d, e, f, g),
    }
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut r = Rng::new(7);
    let tables: Vec<Table> = (0..64).map(|_| table(&mut r)).collect();
    let n = 20_000;
    {
        let mut h = Hash::new("lookup");
        for i in 0..n {
            let t = &tables[i % 64];
            h.add(lookup(bb(t), bb(key(&mut r, t))) as u128);
        }
    }
    {
        let mut h = Hash::new("lookup_pair");
        for i in 0..n {
            let t = &tables[i % 64];
            let (x, y) = lookup_pair(bb(t), bb(key(&mut r, t)));
            h.add((x as u128) << 64 | y as u128);
        }
    }
    {
        let mut h = Hash::new("lookup_multi");
        for i in 0..n {
            let t = &tables[i % 64];
            h.add(lookup_multi(bb(t), bb(key(&mut r, t))) as u128);
        }
    }
    {
        let mut h = Hash::new("scan");
        for i in 0..n {
            let t = &tables[i % 64];
            h.add(scan(bb(t), bb(key(&mut r, t))) as u128);
        }
    }
    {
        let mut h = Hash::new("checked");
        for i in 0..n {
            let t = &tables[i % 64];
            let k = key(&mut r, t);
            match std::panic::catch_unwind(|| checked(bb(t), bb(k))) {
                Ok(v) => h.add(v as u128),
                Err(_) => h.add(u128::MAX ^ k as u128),
            }
        }
    }
    {
        let mut h = Hash::new("depth");
        for i in 0..n {
            let t = &tables[i % 64];
            let k = key(&mut r, t);
            h.add(depth(bb(t), bb(k), bb((i % 50) as u32)) as u128);
        }
        h.add(depth(bb(&tables[0]), bb(u64::MAX), bb(20_000)) as u128);
    }
    {
        let mut h = Hash::new("lookup_big");
        for i in 0..n {
            let t = &tables[i % 64];
            let b = lookup_big(bb(t), bb(key(&mut r, t)));
            for x in b.0 {
                h.add(x as u128);
            }
        }
    }
}
