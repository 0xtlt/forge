// Frame shapes a panic unwinds through and lands in: many values live in
// callee-saved registers, over-aligned and large stack frames, indirect
// calls, results in two registers, in float registers and in memory, a
// pad that reads values computed before the call.
use std::hint::black_box;
use std::panic::{self, AssertUnwindSafe};

struct Note(&'static str, u64);
impl Drop for Note {
    fn drop(&mut self) {
        println!("  drop {} {}", self.0, self.1);
    }
}

#[inline(never)]
fn step(n: u64, at: u64) -> u64 {
    if n == at {
        panic!("step {n}");
    }
    n.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17) ^ n
}

// Seven integers live across every call: more than the callee-saved
// registers, so some of them wait in spill slots.
#[inline(never)]
fn many_live(at: u64, a: u64, b: u64, c: u64, d: u64) -> u64 {
    let n = Note("many_live", a ^ b);
    let e = step(1, at).wrapping_add(a);
    let f = step(2, at).wrapping_add(b ^ e);
    let g = step(3, at).wrapping_add(c ^ f);
    let h = step(4, at).wrapping_add(d ^ g);
    let m = Note("sum", a.wrapping_add(b).wrapping_add(c).wrapping_add(d).wrapping_add(e) ^ f ^ g ^ h);
    let r = step(5, at) ^ a ^ b ^ c ^ d ^ e ^ f ^ g ^ h;
    drop(m);
    drop(n);
    r
}

#[repr(align(64))]
struct Aligned([u64; 8]);

#[inline(never)]
fn over_aligned(at: u64) -> u64 {
    let mut s = Aligned([0; 8]);
    let p = black_box(&mut s);
    assert_eq!(p as *mut Aligned as usize % 64, 0);
    let n = Note("over_aligned", p.0.len() as u64);
    for i in 0..8 {
        p.0[i] = step(i as u64, at);
    }
    let sum = p.0.iter().fold(0u64, |a, &x| a.wrapping_add(x));
    drop(n);
    sum
}

#[inline(never)]
fn large_frame(at: u64) -> u64 {
    let mut buf = [0u64; 2000];
    let n = Note("large_frame", buf.len() as u64);
    let b = black_box(&mut buf);
    for i in 0..10 {
        b[i * 199] = step(i as u64, at);
    }
    let sum = b.iter().fold(0u64, |a, &x| a ^ x);
    drop(n);
    sum
}

#[inline(never)]
fn pair(n: u64, at: u64) -> (u64, u64) {
    (step(n, at), n)
}
#[inline(never)]
fn wide(n: u64, at: u64) -> u128 {
    (step(n, at) as u128) << 64 | n as u128
}
#[inline(never)]
fn float(n: u64, at: u64) -> f64 {
    step(n, at) as f64 / 3.0
}
#[inline(never)]
fn memory(n: u64, at: u64) -> [u64; 5] {
    let s = step(n, at);
    [s, s ^ 1, s ^ 2, s ^ 3, n]
}

#[inline(never)]
fn results(at: u64) -> u64 {
    let _n = Note("results", at);
    let x = black_box(1.5f64);
    let (a, b) = pair(1, at);
    let w = wide(2, at);
    let f = float(3, at) + x;
    let m = memory(4, at);
    let _f = Note("float bits", f.to_bits());
    a ^ b ^ (w >> 64) as u64 ^ w as u64 ^ f.to_bits() ^ m.iter().fold(0, |a, &x| a ^ x)
}

#[inline(never)]
fn indirect(fs: &[&dyn Fn(u64) -> u64], at: u64) -> u64 {
    let mut acc = 0u64;
    let mut k = 0.25f64;
    for (i, f) in fs.iter().enumerate() {
        let _n = Note("indirect", i as u64 ^ acc);
        acc = acc.wrapping_add(f(i as u64 + at));
        k *= 2.0;
        acc ^= k.to_bits();
    }
    acc
}

fn run(title: &str, f: impl FnOnce() -> u64) {
    match panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => println!("{title} -> {v:#x}"),
        Err(e) => println!("{title} -> panic {:?}", e.downcast_ref::<String>()),
    }
}

// Both stack frames keep floating-point values live across the call.
// Unwinding the inner one must recover the outer nonvolatile XMM values.
#[inline(never)]
fn float_frame(seed: f64, call: impl FnOnce()) -> f64 {
    let x = black_box(seed + 1.0);
    let y = black_box(seed + 2.0);
    let z = black_box(seed + 3.0);
    let w = black_box(seed + 4.0);
    call();
    x * y + z * w
}

fn main() {
    panic::set_hook(Box::new(|_| {}));
    for throws in [false, true] {
        let result = float_frame(black_box(2.0), || {
            let inner = panic::catch_unwind(|| float_frame(black_box(10.0), || {
                if black_box(throws) { panic!("floating-point frame"); }
            }));
            assert_eq!(inner.ok(), (!throws).then_some(314.0));
        });
        assert_eq!(result, 42.0);
    }
    for at in 0..7 {
        run(&format!("many_live({at})"), || many_live(at, black_box(11), black_box(22), black_box(33), black_box(44)));
    }
    for at in [3, 8] {
        run(&format!("over_aligned({at})"), || over_aligned(at));
    }
    for at in [9, 10] {
        run(&format!("large_frame({at})"), || large_frame(at));
    }
    for at in 0..6 {
        run(&format!("results({at})"), || results(at));
    }
    let k = black_box(7u64);
    let fs: [&dyn Fn(u64) -> u64; 3] = [&|n| step(n, 1), &move |n| step(n, 3) ^ k, &|n| step(n, 5)];
    for at in 0..5 {
        run(&format!("indirect({at})"), || indirect(&fs, at));
    }
}
