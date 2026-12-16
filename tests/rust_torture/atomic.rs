// Atomics and volatile torture: every atomic width with every ordering,
// fetch_* returning the previous value, compare_exchange (strong and weak,
// success and failure), fetch_update, 128-bit-adjacent patterns, threads
// incrementing shared counters (deterministic totals), a spin lock with
// Acquire/Release, and volatile loads/stores that must not be merged.

use std::hint::black_box as bb;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI8, AtomicI16, AtomicI32, AtomicI64, AtomicIsize, AtomicU8, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
include!("common.rs");

macro_rules! atomic_suite {
    ($a:ty, $t:ty, $name:literal) => {{
        #[inline(never)]
        fn ops(x: &$a, v: $t, h: &mut Hash) {
            h.add(x.fetch_add(v, SeqCst) as u128);
            h.add(x.fetch_sub(v.rotate_left(3), AcqRel) as u128);
            h.add(x.fetch_and(!v, Release) as u128);
            h.add(x.fetch_or(v >> 1, Acquire) as u128);
            h.add(x.fetch_xor(v, Relaxed) as u128);
            h.add(x.fetch_nand(v, SeqCst) as u128);
            h.add(x.fetch_max(v, SeqCst) as u128);
            h.add(x.fetch_min(v.wrapping_mul(3), AcqRel) as u128);
            h.add(x.swap(v ^ 0x55 as $t, SeqCst) as u128);
            let cur = x.load(Acquire);
            h.add(match x.compare_exchange(cur, v, AcqRel, Acquire) { Ok(p) => p as u128, Err(p) => 1 << 100 | p as u128 });
            h.add(match x.compare_exchange(cur, v, SeqCst, Relaxed) { Ok(p) => p as u128, Err(p) => 1 << 100 | p as u128 });
            let mut old = x.load(Relaxed);
            loop {
                match x.compare_exchange_weak(old, old.wrapping_add(1), Release, Relaxed) {
                    Ok(_) => break,
                    Err(o) => old = o,
                }
            }
            h.add(x.fetch_update(SeqCst, SeqCst, |p| if p & 1 == 0 { Some(p.wrapping_mul(5)) } else { None }).map_or_else(|e| 1 << 90 | e as u128, |p| p as u128));
            x.store(x.load(SeqCst).wrapping_add(v), Release);
            h.add(x.load(SeqCst) as u128);
        }
        let x = <$a>::new(0 as $t);
        let mut h = Hash::new($name);
        for v in inputs(55, 60) {
            ops(bb(&x), bb(v as $t), &mut h);
        }
    }};
}

#[inline(never)]
fn threads() -> (u64, u64, usize) {
    let counter = Arc::new(AtomicU64::new(0));
    let lock = Arc::new(AtomicBool::new(false));
    let shared = Arc::new(AtomicU64::new(0));
    let hits = Arc::new(AtomicUsize::new(0));
    let hs: Vec<_> = (0..4)
        .map(|t| {
            let (counter, lock, shared, hits) = (counter.clone(), lock.clone(), shared.clone(), hits.clone());
            std::thread::spawn(move || {
                for i in 0..2000u64 {
                    counter.fetch_add(i ^ t, Relaxed);
                    while lock.compare_exchange_weak(false, true, Acquire, Relaxed).is_err() {
                        std::hint::spin_loop();
                    }
                    // Non-atomic-looking read-modify-write under the lock.
                    let v = shared.load(Relaxed);
                    shared.store(v.wrapping_mul(1).wrapping_add(i + 1), Relaxed);
                    lock.store(false, Release);
                    if i % 97 == 0 {
                        hits.fetch_add(1, SeqCst);
                    }
                }
            })
        })
        .collect();
    for t in hs {
        t.join().unwrap();
    }
    (counter.load(SeqCst), shared.load(SeqCst), hits.load(SeqCst))
}

#[inline(never)]
fn volatile(buf: &mut [u32; 8], k: u32) -> u32 {
    let p = buf.as_mut_ptr();
    unsafe {
        p.write_volatile(k);
        p.write_volatile(k + 1);
        p.add(3).write_volatile(p.read_volatile() * 2);
        let a = p.add(3).read_volatile();
        let b = p.add(3).read_volatile();
        p.add(7).write_volatile(a ^ b ^ 0xff);
        let mut s = 0u32;
        for i in 0..8 {
            s = s.wrapping_mul(31).wrapping_add(p.add(i).read_volatile());
        }
        s
    }
}

#[inline(never)]
fn fences(x: &AtomicU32, y: &AtomicU32) -> u32 {
    x.store(1, Relaxed);
    std::sync::atomic::fence(Release);
    y.store(2, Relaxed);
    std::sync::atomic::fence(SeqCst);
    let a = y.load(Relaxed);
    std::sync::atomic::fence(Acquire);
    std::sync::atomic::compiler_fence(SeqCst);
    a + x.load(Relaxed)
}

fn main() {
    atomic_suite!(AtomicU8, u8, "u8");
    atomic_suite!(AtomicI8, i8, "i8");
    atomic_suite!(AtomicU16, u16, "u16");
    atomic_suite!(AtomicI16, i16, "i16");
    atomic_suite!(AtomicU32, u32, "u32");
    atomic_suite!(AtomicI32, i32, "i32");
    atomic_suite!(AtomicU64, u64, "u64");
    atomic_suite!(AtomicI64, i64, "i64");
    atomic_suite!(AtomicUsize, usize, "usize");
    atomic_suite!(AtomicIsize, isize, "isize");
    let mut h = Hash::new("bool");
    let b = AtomicBool::new(false);
    for i in 0..10 {
        h.add(b.fetch_xor(bb(i & 1 == 0), SeqCst) as u128);
        h.add(b.fetch_and(bb(i % 3 != 0), AcqRel) as u128);
        h.add(b.fetch_or(bb(i % 4 == 0), Release) as u128);
        h.add(b.fetch_nand(bb(i % 5 == 0), SeqCst) as u128);
        h.add(b.compare_exchange(true, false, SeqCst, SeqCst).is_ok() as u128);
    }
    drop(h);
    if cfg!(target_os = "wasi") {
        // wasm32-wasip1 has no threads.
        println!("threads skip");
    } else {
        let mut h = Hash::new("threads");
        let (c, s, n) = threads();
        h.add(c as u128 ^ (s as u128) << 64 ^ n as u128);
        drop(h);
    }
    let mut h = Hash::new("volatile");
    let mut buf = [0u32; 8];
    for k in 0..20 {
        h.add(volatile(bb(&mut buf), bb(k)) as u128);
    }
    h.add(fences(bb(&AtomicU32::new(5)), bb(&AtomicU32::new(6))) as u128);
}
