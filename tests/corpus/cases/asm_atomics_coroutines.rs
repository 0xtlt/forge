//! deps: portable-atomic = "1"
//! deps: generator = "0.8"
// Crates built on assembly: portable-atomic's 128-bit atomics (inline asm
// with labels, explicit registers, exclusive load/store loops) and
// generator's stackful coroutines (global_asm! context switch).

use portable_atomic::{AtomicI128, AtomicU128, Ordering};
use std::sync::Arc;

fn atomics() {
    let a = AtomicU128::new(0x0123_4567_89ab_cdef_0011_2233_4455_6677);
    println!("load {:032x}", a.load(Ordering::SeqCst));
    println!("swap {:032x}", a.swap(u128::MAX - 5, Ordering::AcqRel));
    println!("add {:032x}", a.fetch_add(7, Ordering::SeqCst));
    println!("sub {:032x}", a.fetch_sub(1 << 70, Ordering::Relaxed));
    println!("and {:032x}", a.fetch_and(!(0xff << 64), Ordering::SeqCst));
    println!("or {:032x}", a.fetch_or(0xf0f0 << 100, Ordering::SeqCst));
    println!("xor {:032x}", a.fetch_xor(u128::MAX / 5, Ordering::SeqCst));
    println!("nand {:032x}", a.fetch_nand(u128::MAX / 7, Ordering::SeqCst));
    println!("max {:032x}", a.fetch_max(1 << 127, Ordering::SeqCst));
    println!("min {:032x}", a.fetch_min(12345, Ordering::SeqCst));
    println!("not {:032x}", a.fetch_not(Ordering::SeqCst));
    println!("neg {:032x}", a.fetch_neg(Ordering::SeqCst));
    println!("cas {:x?}", a.compare_exchange(5, 9, Ordering::SeqCst, Ordering::SeqCst));
    let cur = a.load(Ordering::Acquire);
    println!("cas {:x?}", a.compare_exchange(cur, 42, Ordering::AcqRel, Ordering::Relaxed));
    println!("weak {:x?}", a.compare_exchange_weak(1, 2, Ordering::SeqCst, Ordering::SeqCst));
    a.store(u128::MAX / 3, Ordering::Release);
    println!("load {:032x}", a.load(Ordering::Relaxed));

    let s = AtomicI128::new(-5);
    println!("imax {}", s.fetch_max(-100, Ordering::SeqCst));
    println!("imin {}", s.fetch_min(-(1 << 100), Ordering::SeqCst));
    println!("iadd {}", s.fetch_add(i128::MAX, Ordering::SeqCst));
    println!("i {}", s.load(Ordering::SeqCst));

    let counter = Arc::new(AtomicU128::new(0));
    let threads: Vec<_> = (0..4u128)
        .map(|t| {
            let c = counter.clone();
            std::thread::spawn(move || {
                for i in 0..20_000u128 {
                    c.fetch_add((t + 1) << 60 | i, Ordering::SeqCst);
                    let _ = c.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| Some(v.wrapping_add(1 << 100)));
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    println!("threads {:032x}", counter.load(Ordering::SeqCst));
}

fn coroutines() {
    let g = generator::Gn::new_scoped(|mut s| {
        let (mut a, mut b) = (0u64, 1u64);
        while a < 1000 {
            s.yield_(a);
            (a, b) = (b, a + b);
        }
        // Returned, not `done!()`: that unwinds, and the corpus builds
        // with panic=abort. Every generator here runs to completion.
        a
    });
    println!("fib {:?}", g.collect::<Vec<u64>>());

    let mut g = generator::Gn::<u32>::new_scoped(|mut s| {
        let mut total = 0u32;
        loop {
            let x = s.yield_(total).unwrap_or(0);
            if x == 0 {
                break;
            }
            total += x * x;
        }
        total
    });
    g.raw_send(None);
    for x in [3u32, 4, 12, 0] {
        println!("send {x} -> {:?}", g.send(x));
    }
    println!("done {}", g.is_done());
}

fn main() {
    atomics();
    coroutines();
}
