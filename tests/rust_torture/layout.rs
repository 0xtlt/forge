// Layout and ABI torture: packed structs (unaligned fields), over-aligned
// structs (`repr(align(64))`), large structs by value as arguments and
// returns (indirect / sret), small aggregates in register pairs, mixed float
// and integer structs (HFAs), `extern "C"` and Rust ABIs, many arguments
// spilling to the stack, enums with payloads, and hand-made bitfields.

use std::hint::black_box as bb;
include!("common.rs");

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Packed {
    a: u8,
    b: u64,
    c: u16,
    d: u32,
    e: i128,
}

#[repr(C, packed(2))]
#[derive(Clone, Copy)]
struct Packed2 {
    a: u8,
    b: u32,
    c: f64,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Aligned {
    x: u32,
    y: [u8; 3],
}

#[derive(Clone, Copy)]
struct Big {
    a: u64,
    b: [u32; 7],
    c: f64,
    d: i8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Hfa {
    x: f32,
    y: f32,
    z: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Hfa4d {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Mixed {
    a: u8,
    b: f32,
    c: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Pair16 {
    a: u64,
    b: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Odd {
    a: [u8; 11],
}

#[derive(Clone, Copy)]
enum Payload {
    None,
    Small(u8),
    Wide(u64, u64),
    Float(f32, i16),
    Arr([u16; 5]),
}

#[inline(never)]
fn packed_rw(mut p: Packed, k: u64) -> Packed {
    let b = p.b;
    let e = p.e;
    p.a = p.a.wrapping_add(k as u8);
    p.b = b.rotate_left(k as u32) ^ p.d as u64;
    p.c = { p.c }.wrapping_mul(3);
    p.d = { p.d } ^ (b >> 7) as u32;
    p.e = e.wrapping_mul(-(k as i128)) ^ (b as i128);
    p
}

#[inline(never)]
fn packed_slice(ps: &mut [Packed2]) -> f64 {
    let mut s = 0.0;
    for p in ps.iter_mut() {
        let c = p.c;
        p.b = { p.b }.wrapping_add(c as u32);
        s += c * p.a as f64;
        p.c = c * -0.5;
    }
    s
}

#[inline(never)]
fn aligned(a: Aligned, arr: &[Aligned]) -> (usize, u32) {
    let addr_ok = arr.iter().all(|x| x as *const Aligned as usize % 64 == 0) && (&a as *const Aligned as usize) % 64 == 0;
    (addr_ok as usize, arr.iter().fold(a.x, |s, x| s.wrapping_mul(7) ^ x.x ^ x.y[2] as u32))
}

#[inline(never)]
fn big_val(b: Big, c: Big, k: u32) -> Big {
    let mut r = b;
    for i in 0..7 {
        r.b[i] = b.b[(i + k as usize) % 7].wrapping_add(c.b[i]);
    }
    r.a = b.a ^ c.a.wrapping_shl(k);
    r.c = b.c * c.c - k as f64;
    r.d = b.d.wrapping_sub(c.d);
    r
}

#[inline(never)]
extern "C" fn c_big(b: Big, h: Hfa, m: Mixed, p: Pair16, o: Odd) -> Big {
    let mut r = b;
    r.c += (h.x + h.y * 2.0 + h.z * 3.0) as f64;
    r.a ^= m.a as u64 | (m.c as u64) << 8 | (m.b.to_bits() as u64) << 24;
    r.b[0] ^= p.a as u32;
    r.b[1] ^= (p.b >> 32) as u32;
    r.b[2] ^= o.a.iter().fold(0u32, |s, &x| s.wrapping_mul(31) ^ x as u32);
    r
}

#[inline(never)]
extern "C" fn c_hfa(a: Hfa, b: Hfa4d, s: f32) -> Hfa4d {
    Hfa4d { a: b.d * a.x as f64, b: b.c + a.y as f64, c: b.b - a.z as f64, d: b.a * s as f64 }
}

#[inline(never)]
extern "C" fn c_mixed(m: Mixed, o: Odd) -> Mixed {
    Mixed { a: m.a ^ o.a[10], b: -m.b, c: m.c.swap_bytes() }
}

#[inline(never)]
extern "C" fn c_pair(a: Pair16, b: Pair16) -> Pair16 {
    Pair16 { a: a.a.wrapping_add(b.b as u64), b: a.b.wrapping_sub(b.a as i64) }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn many(a: u8, b: i16, c: f32, d: u64, e: f64, f: i128, g: u32, h: f32, i: i8, j: Pair16, k: f64, l: u16, m: Hfa, n: u128, o: bool, p: char, q: i64, r: f64, s: f32, t: u8) -> u128 {
    let x = a as u128 ^ (b as u128) << 3 ^ c.to_bits() as u128 ^ (d as u128) << 7 ^ (e.to_bits() as u128) << 11 ^ f as u128;
    let y = g as u128 ^ (h.to_bits() as u128) << 5 ^ i as u128 ^ (j.a as u128) << 9 ^ j.b as u128 ^ (k.to_bits() as u128) << 13 ^ l as u128;
    let z = m.x.to_bits() as u128 ^ (m.z.to_bits() as u128) << 40 ^ n ^ (o as u128) << 100 ^ (p as u128) << 60 ^ q as u128 ^ (r.to_bits() as u128) << 17 ^ (s.to_bits() as u128) << 70 ^ t as u128;
    x.wrapping_mul(3) ^ y.rotate_left(17) ^ z
}

#[inline(never)]
extern "C" fn c_many(a: u8, b: i16, c: f32, d: u64, e: f64, f: u32, g: f32, h: i8, i: f64, j: u16, k: f64, l: f32, m: f64, n: u64, o: f32, p: i32, q: f64, r: u8) -> f64 {
    a as f64 + b as f64 * 2.0 + c as f64 * 3.0 + d as f64 * 4.0 + e * 5.0 + f as f64 * 6.0 + g as f64 * 7.0 + h as f64 * 8.0 + i * 9.0 + j as f64 * 10.0 + k * 11.0 + l as f64 * 12.0 + m * 13.0 + n as f64 * 14.0 + o as f64 * 15.0 + p as f64 * 16.0 + q * 17.0 + r as f64 * 18.0
}

#[inline(never)]
fn payload(p: Payload) -> u128 {
    match p {
        Payload::None => 1,
        Payload::Small(x) => x as u128 + 2,
        Payload::Wide(a, b) => (a as u128) << 64 | b as u128,
        Payload::Float(f, s) => f.to_bits() as u128 ^ (s as u128) << 40,
        Payload::Arr(a) => a.iter().fold(0u128, |s, &x| s << 16 | x as u128),
    }
}
#[inline(never)]
fn make_payload(k: u64) -> Payload {
    match k % 5 {
        0 => Payload::None,
        1 => Payload::Small(k as u8),
        2 => Payload::Wide(k, !k),
        3 => Payload::Float(k as f32 * 0.25, k as i16),
        _ => Payload::Arr([k as u16, (k >> 16) as u16, (k >> 32) as u16, (k >> 48) as u16, 7]),
    }
}

// A 3/7/22-bit field layout packed into a u32.
#[inline(never)]
fn bf_set(w: u32, f: u32, v: u32) -> u32 {
    let (shift, bits) = [(0u32, 3u32), (3, 7), (10, 22)][f as usize % 3];
    let mask = ((1u64 << bits) - 1) as u32;
    (w & !(mask << shift)) | ((v & mask) << shift)
}
#[inline(never)]
fn bf_get(w: u32, f: u32, signed: bool) -> i32 {
    let (shift, bits) = [(0u32, 3u32), (3, 7), (10, 22)][f as usize % 3];
    if signed { ((w << (32 - shift - bits)) as i32) >> (32 - bits) } else { ((w >> shift) & ((1u32 << bits) - 1)) as i32 }
}

fn main() {
    let mut r = Rng::new(99);
    let mut h = Hash::new("packed");
    let mut p = Packed { a: 1, b: 0x0123_4567_89ab_cdef, c: 0xbeef, d: 0xdead_0001, e: -12345678901234567890123 };
    for k in 0..64 {
        p = packed_rw(bb(p), bb(k));
        h.add(p.a as u128 ^ ({ p.b } as u128) << 8 ^ ({ p.c } as u128) << 72 ^ ({ p.d } as u128) << 88 ^ { p.e } as u128);
    }
    let mut ps: Vec<Packed2> = (0..37).map(|i| Packed2 { a: i as u8, b: r.next() as u32, c: i as f64 * 1.25 - 3.0 }).collect();
    for n in [0usize, 1, 2, 3, 15, 16, 37] {
        h.add(packed_slice(bb(&mut ps[..n])).to_bits() as u128);
    }
    for q in &ps {
        h.add({ q.b } as u128 ^ ({ q.c }.to_bits() as u128) << 32);
    }
    h.add(std::mem::size_of::<Packed>() as u128 | (std::mem::size_of::<Packed2>() as u128) << 8 | (std::mem::align_of::<Packed2>() as u128) << 16);
    drop(h);
    let mut h = Hash::new("aligned");
    let arr: Vec<Aligned> = (0..9).map(|i| Aligned { x: i * 77, y: [i as u8, 2, i as u8 ^ 5] }).collect();
    let (ok, s) = aligned(bb(Aligned { x: 3, y: [1, 2, 3] }), bb(&arr));
    h.add(ok as u128 | (s as u128) << 8 | (std::mem::size_of::<Aligned>() as u128) << 40);
    drop(h);
    let mut h = Hash::new("big_by_value");
    let mut b = Big { a: 7, b: [1, 2, 3, 4, 5, 6, 7], c: 1.5, d: -3 };
    let c = Big { a: u64::MAX - 5, b: [9, 8, 7, 6, 5, 4, 3], c: -0.75, d: 100 };
    for k in 0..20 {
        b = big_val(bb(b), bb(c), bb(k));
        h.add(b.a as u128 ^ (b.c.to_bits() as u128) << 64 ^ b.d as u128);
        for x in b.b {
            h.add(x as u128);
        }
    }
    drop(h);
    let mut h = Hash::new("extern_c");
    for k in 0..16u64 {
        let hf = Hfa { x: k as f32, y: -(k as f32) * 0.5, z: 1.0 / (k as f32 + 1.0) };
        let m = Mixed { a: k as u8, b: k as f32 * 3.5, c: (k * 1000) as u16 };
        let pr = Pair16 { a: r.next(), b: r.next() as i64 };
        let o = Odd { a: [k as u8; 11] };
        let rb = c_big(bb(b), bb(hf), bb(m), bb(pr), bb(o));
        h.add(rb.a as u128 ^ (rb.c.to_bits() as u128) << 64 ^ rb.b.iter().fold(0u128, |s, &x| s << 8 ^ x as u128));
        let d = c_hfa(bb(hf), bb(Hfa4d { a: 1.0, b: -2.0, c: k as f64, d: 0.125 }), bb(2.5));
        h.add(d.a.to_bits() as u128 ^ (d.b.to_bits() as u128) << 64);
        h.add(d.c.to_bits() as u128 ^ (d.d.to_bits() as u128) << 64);
        let mm = c_mixed(bb(m), bb(o));
        h.add(mm.a as u128 ^ (mm.b.to_bits() as u128) << 8 ^ (mm.c as u128) << 40);
        let pp = c_pair(bb(pr), bb(Pair16 { a: k, b: -(k as i64) }));
        h.add(pp.a as u128 ^ (pp.b as u128) << 64);
        h.add(c_many(bb(k as u8), -3, 1.5, k, 2.25, 77, -0.5, -8, 1e10, 65535, -1.0, 0.1, 1e-3, u64::MAX, 3.0, -7, 0.0, 255).to_bits() as u128);
        h.add(many(bb(k as u8), -3, 1.5, k, 2.25, -(k as i128) << 90, 77, -0.5, -8, pr, 1e10, 65535, hf, u128::MAX / (k as u128 + 1), k & 1 == 0, 'λ', -7, 0.0, f32::MIN_POSITIVE, 255));
    }
    drop(h);
    let mut h = Hash::new("enum_payload");
    for k in 0..50 {
        h.add(payload(make_payload(bb(r.next() ^ k))));
    }
    drop(h);
    let mut h = Hash::new("bitfield");
    let mut w = 0u32;
    for k in 0..200u32 {
        let v = r.next() as u32;
        w = bf_set(bb(w), bb(k), bb(v));
        h.add(w as u128);
        for f in 0..3 {
            h.add(bf_get(bb(w), bb(f), false) as u32 as u128 ^ (bf_get(bb(w), bb(f), true) as u32 as u128) << 32);
        }
    }
}
