// Edge cases of the WebAssembly backend (tests/run_wasm.sh): 128-bit
// arithmetic, wrapping / checked division and remainder at the type limits,
// shifts and rotates by every amount, indirect calls through tables of
// several signatures, over-aligned stack data and relocated statics.
use std::hint::black_box as bb;

#[inline(never)]
fn i128_ops(a: i128, b: i128) -> [i128; 12] {
    [
        a.wrapping_add(b),
        a.wrapping_sub(b),
        a.wrapping_mul(b),
        a.checked_div(b).unwrap_or(7),
        a.checked_rem(b).unwrap_or(9),
        a & b,
        a | b,
        a ^ b,
        a.wrapping_neg(),
        !a,
        a.min(b),
        a.max(b),
    ]
}

#[inline(never)]
fn u128_ops(a: u128, b: u128) -> [u128; 8] {
    [
        a.checked_div(b).unwrap_or(1),
        a.checked_rem(b).unwrap_or(2),
        a.wrapping_mul(b),
        a.leading_zeros() as u128,
        a.trailing_zeros() as u128,
        a.count_ones() as u128,
        a.swap_bytes(),
        a.reverse_bits(),
    ]
}

#[inline(never)]
fn shifts(a: i128, s: u32) -> (i128, i128, u128, u128, u128) {
    (a.wrapping_shl(s), a.wrapping_shr(s), (a as u128).wrapping_shr(s), (a as u128).rotate_left(s), (a as u128).rotate_right(s))
}

#[inline(never)]
fn overflow128(a: i128, b: i128) -> (bool, bool, bool, bool, bool, bool) {
    (
        a.overflowing_add(b).1,
        a.overflowing_sub(b).1,
        a.overflowing_mul(b).1,
        (a as u128).overflowing_add(b as u128).1,
        (a as u128).overflowing_sub(b as u128).1,
        (a as u128).overflowing_mul(b as u128).1,
    )
}

macro_rules! divrem {
    ($name:ident, $t:ty) => {
        #[inline(never)]
        fn $name(a: $t, b: $t) -> String {
            format!(
                "{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
                a.checked_div(b),
                a.checked_rem(b),
                if b != 0 { Some(a.wrapping_div(b)) } else { None },
                if b != 0 { Some(a.wrapping_rem(b)) } else { None },
                if b != 0 { Some(a.overflowing_div(b)) } else { None },
                if b != 0 { Some(a.overflowing_rem(b)) } else { None },
                a.checked_div_euclid(b),
                a.checked_rem_euclid(b),
            )
        }
    };
}
divrem!(dr_i8, i8);
divrem!(dr_i16, i16);
divrem!(dr_i32, i32);
divrem!(dr_i64, i64);
divrem!(dr_i128, i128);
divrem!(dr_u8, u8);
divrem!(dr_u16, u16);
divrem!(dr_u32, u32);
divrem!(dr_u64, u64);
divrem!(dr_u128, u128);

#[inline(never)]
fn narrow(a: i8, b: i8, c: u16, d: u16) -> (i8, u8, i16, u16, u32, u32, u32, i8, u16, bool, bool) {
    (
        a.wrapping_mul(b),
        (a as u8).wrapping_add(b as u8),
        (c as i16).wrapping_shr(d as u32),
        c.rotate_left(d as u32),
        (a as u8).leading_zeros(),
        c.trailing_zeros(),
        (b as u8).count_ones(),
        a.wrapping_shl(b as u32),
        c.swap_bytes(),
        a < b,
        c > d,
    )
}

fn add1(x: i32) -> i32 { x.wrapping_add(1) }
fn dbl(x: i32) -> i32 { x.wrapping_mul(2) }
fn neg(x: i32) -> i32 { x.wrapping_neg() }
fn wide(x: i64, y: i64) -> i64 { x.wrapping_mul(y) ^ 0x5555 }
fn mix(x: f64, y: i32) -> f64 { x * y as f64 + 0.5 }
fn big(x: u128, y: u128) -> u128 { x.wrapping_mul(y).rotate_left(17) }
fn pair(x: u64) -> (u64, u64) { (x.wrapping_add(1), x.rotate_left(9)) }

trait Op { fn run(&self, x: u64) -> u64; }
struct A(u64); struct B(u64, u64);
impl Op for A { fn run(&self, x: u64) -> u64 { x.wrapping_mul(self.0) } }
impl Op for B { fn run(&self, x: u64) -> u64 { (x ^ self.0).wrapping_add(self.1) } }

#[inline(never)]
fn indirect(sel: usize, x: i32) -> (i32, i64, f64, u128, (u64, u64), u64) {
    let unary: [fn(i32) -> i32; 3] = [add1, dbl, neg];
    let f = bb(unary[sel % 3]);
    let g: fn(i64, i64) -> i64 = bb(wide);
    let h: fn(f64, i32) -> f64 = bb(mix);
    let k: fn(u128, u128) -> u128 = bb(big);
    let p: fn(u64) -> (u64, u64) = bb(pair);
    let ops: [Box<dyn Op>; 2] = [Box::new(A(31)), Box::new(B(0xff00, 77))];
    (f(x), g(x as i64, -3), h(1.25, x), k(x as u128, u128::MAX / 3), p(x as u64), bb(&ops)[sel % 2].run(x as u64))
}

#[repr(align(16))]
#[derive(Clone, Copy)]
struct Aligned([u8; 16]);

#[repr(C, align(32))]
struct Aligned32(u8);
#[repr(C, align(64))]
struct Aligned64(u8);

#[inline(never)]
fn aligned_stack(depth: u32, seed: u8) -> usize {
    let a = bb(Aligned([seed; 16]));
    let odd = bb([seed; 3]);
    let b = Aligned32(seed);
    let c = Aligned64(seed.wrapping_add(1));
    let p = &a as *const Aligned as usize;
    assert_eq!(p % 16, 0);
    assert_eq!(bb(&raw const b as usize) % 32, 0);
    assert_eq!(bb(&raw const c as usize) % 64, 0);
    let here = (p % 16) + a.0[depth as usize % 16] as usize + odd[1] as usize;
    let child = if depth == 0 { 0 } else { aligned_stack(depth - 1, seed.wrapping_add(3)) };
    here + child + bb(&b).0 as usize + bb(&c).0 as usize
}

static WORDS: [&str; 4] = ["alpha", "beta", "gamma", "delta"];
static TABLE: [&[u16]; 3] = [&[1, 2, 3], &[40, 50], &[600]];
static mut COUNTER: u64 = 5;
static FNS: [fn(i32) -> i32; 3] = [neg, add1, dbl];

#[inline(never)]
fn statics(i: usize) -> (usize, u16, u64, i32) {
    let c = unsafe {
        let p = &raw mut COUNTER;
        *p = (*p).wrapping_mul(3).wrapping_add(i as u64);
        *p
    };
    (bb(&WORDS)[i % 4].len(), bb(&TABLE)[i % 3].iter().sum(), c, bb(&FNS)[i % 3](i as i32))
}

#[inline(never)]
fn floats(x: f64, y: f32) -> ((i32, u32, i64, u64, i128, u128, i8, u16), (f64, f32, f64, f64, f64)) {
    ((x as i32, x as u32, x as i64, x as u64, x as i128, x as u128, y as i8, y as u16), (x.min(y as f64), y.max(x as f32), x.round(), x.trunc(), (x as f32 as f64).abs().sqrt()))
}

#[inline(never)]
fn hash128(i128s: &[i128]) -> u128 {
    let mut h = 0u128;
    for &a in i128s {
        for &b in i128s {
            let (a, b) = (bb(a), bb(b));
            for v in i128_ops(a, b) { h = h.rotate_left(5) ^ v as u128; }
            for v in u128_ops(a as u128, b as u128) { h = h.rotate_left(7) ^ v; }
            let o = overflow128(a, b);
            h = h.wrapping_mul(31).wrapping_add(o.0 as u128 | (o.1 as u128) << 1 | (o.2 as u128) << 2 | (o.3 as u128) << 3 | (o.4 as u128) << 4 | (o.5 as u128) << 5);
        }
        println!("i128 {a}: {h:#034x} {}", dr_i128(a, bb(i128s[(a as usize) % i128s.len()])));
        for s in [0u32, 1, 31, 32, 63, 64, 65, 100, 127, 128, 129, 200] {
            let r = shifts(a, bb(s));
            h = h.rotate_left(3) ^ r.0 as u128 ^ (r.1 as u128).rotate_left(11) ^ r.2.rotate_left(23) ^ r.3.rotate_left(41) ^ r.4.rotate_left(59);
        }
    }
    h
}

#[inline(never)]
fn scan_and_join_tags(csv: &str, needle: &str) -> (usize, bool, String) {
    let tags: Vec<String> = csv.split(',').map(|x| x.trim().to_string()).collect();
    let mut hit = false;
    for t in &tags {
        if t.as_str() == "no-discount" || t.as_str() == needle {
            hit = true;
        }
    }
    let joined = tags.join(",");
    (tags.len(), hit, joined)
}

fn main() {
    let i128s = [0i128, 1, -1, 2, -2, 3, 10, i64::MAX as i128, i64::MIN as i128, u64::MAX as i128, i128::MAX, i128::MIN, i128::MAX - 1, i128::MIN + 1, 0x1234_5678_9abc_def0_0fed_cba9_8765_4321, -0x7654_3210_fedc_ba98_0123_4567_89ab_cdef, 1 << 64, -(1 << 64), (1 << 100) + 12345];
    let h = hash128(&i128s);
    println!("i128 hash {h:#034x}");
    for &a in &[i128::MIN, -1, 0, 7] { for &b in &[-1i128, 0, 1, i128::MIN] { println!("dr_i128 {}", dr_i128(bb(a), bb(b))); } }
    for &a in &[u128::MAX, 0, 9] { for &b in &[u128::MAX, 0, 2] { println!("dr_u128 {}", dr_u128(bb(a), bb(b))); } }
    for &a in &[i8::MIN, -1, 0, 1, 100, i8::MAX] { for &b in &[i8::MIN, -1, 0, 1, 7, i8::MAX] { println!("dr_i8 {a} {b}: {}", dr_i8(bb(a), bb(b))); } }
    for &a in &[i16::MIN, -1, 0, 1, 1000, i16::MAX] { for &b in &[i16::MIN, -1, 0, 3, i16::MAX] { println!("dr_i16 {a} {b}: {}", dr_i16(bb(a), bb(b))); } }
    for &a in &[i32::MIN, -1, 0, 1, 123456, i32::MAX] { for &b in &[i32::MIN, -1, 0, 3, i32::MAX] { println!("dr_i32 {a} {b}: {}", dr_i32(bb(a), bb(b))); } }
    for &a in &[i64::MIN, -1, 0, 1, 1 << 40, i64::MAX] { for &b in &[i64::MIN, -1, 0, 3, i64::MAX] { println!("dr_i64 {a} {b}: {}", dr_i64(bb(a), bb(b))); } }
    for &a in &[0u8, 1, 200, u8::MAX] { for &b in &[0u8, 1, 7, u8::MAX] { println!("dr_u8 {a} {b}: {}", dr_u8(bb(a), bb(b))); } }
    for &a in &[0u16, 1, 50000, u16::MAX] { for &b in &[0u16, 1, 7, u16::MAX] { println!("dr_u16 {a} {b}: {}", dr_u16(bb(a), bb(b))); } }
    for &a in &[0u32, 1, 3_000_000_000, u32::MAX] { for &b in &[0u32, 1, 7, u32::MAX] { println!("dr_u32 {a} {b}: {}", dr_u32(bb(a), bb(b))); } }
    for &a in &[0u64, 1, 1 << 63, u64::MAX] { for &b in &[0u64, 1, 7, u64::MAX] { println!("dr_u64 {a} {b}: {}", dr_u64(bb(a), bb(b))); } }
    for &a in &[i8::MIN, -3, 0, 5, i8::MAX] { for &c in &[0u16, 1, 0x8001, u16::MAX] { println!("narrow {:?}", narrow(bb(a), bb(a.wrapping_mul(7).wrapping_add(3)), bb(c), bb(c.wrapping_mul(5) % 19))); } }
    for sel in 0..6 { println!("indirect {:?}", indirect(bb(sel), bb(sel as i32 * 1000 - 2500))); }
    println!("aligned {}", aligned_stack(bb(40), bb(9)));
    for i in 0..7 { println!("statics {:?}", statics(bb(i))); }
    for &x in &[0.0f64, -0.0, 1.5, -2.5, 3.99e9, -3.99e9, 1e19, -1e19, 1e39, -1e39, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 255.7, -128.9, 65535.5] {
        println!("floats {:?}", floats(bb(x), bb(x as f32)));
    }
    for &(csv, needle) in &[
        ("summer,cotton", "vip"),
        ("a,bb,ccc,dddd,no-discount,super-long-tag-over-sixteen-bytes", "vip"),
        ("alpha,beta,gamma,delta", "gamma"),
        ("", "no-discount"),
    ] {
        println!("tags {:?}", scan_and_join_tags(bb(csv), bb(needle)));
    }
}
