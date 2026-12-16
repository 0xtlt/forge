// 128-bit atomics (`core` instantiates them for `AtomicU128`'s `Debug`, so
// building std needs them): every operation, alone and from four threads.
#![feature(integer_atomics)]

use std::hint::black_box as bb;
use std::sync::atomic::{AtomicI128, AtomicU128, Ordering::*};
use std::sync::Arc;

const BIG: u128 = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;

fn main() {
    let a = AtomicU128::new(bb(BIG));
    println!("{:#x} {:?}", a.load(SeqCst), a);
    a.store(bb(u128::MAX - 5), Release);
    println!("{:#x}", a.load(Acquire));
    println!("{:#x} {:#x}", a.swap(bb(7), AcqRel), a.load(Relaxed));
    println!("{:#x} {:#x}", a.fetch_add(bb(u64::MAX as u128), SeqCst), a.load(SeqCst));
    println!("{:#x} {:#x}", a.fetch_sub(bb(1 << 100), SeqCst), a.load(SeqCst));
    println!("{:#x} {:#x}", a.fetch_and(bb(!0xff << 60), SeqCst), a.load(SeqCst));
    println!("{:#x} {:#x}", a.fetch_or(bb(BIG), SeqCst), a.load(SeqCst));
    println!("{:#x} {:#x}", a.fetch_xor(bb(u128::MAX), SeqCst), a.load(SeqCst));
    println!("{:#x} {:#x}", a.fetch_nand(bb(BIG << 3), SeqCst), a.load(SeqCst));
    println!("{:#x} {:#x}", a.fetch_max(bb(1 << 127), SeqCst), a.load(SeqCst));
    println!("{:#x} {:#x}", a.fetch_min(bb(1 << 90), SeqCst), a.load(SeqCst));
    println!("{:?} {:#x}", a.compare_exchange(bb(1 << 90), bb(BIG), SeqCst, SeqCst), a.load(SeqCst));
    println!("{:?} {:#x}", a.compare_exchange(bb(1 << 90), bb(3), SeqCst, Relaxed), a.load(SeqCst));
    let mut cur = a.load(Relaxed);
    while let Err(c) = a.compare_exchange_weak(cur, cur.rotate_left(17), SeqCst, Relaxed) {
        cur = c;
    }
    println!("{:#x} {:?}", a.load(SeqCst), a.try_update(SeqCst, SeqCst, |v| (v % 3 == 0).then_some(v / 3)));

    let s = AtomicI128::new(bb(-5));
    println!("{} {}", s.fetch_max(bb(-9), SeqCst), s.fetch_min(bb(-(1 << 100)), SeqCst));
    println!("{} {}", s.fetch_max(bb(4), SeqCst), s.load(SeqCst));
    println!("{} {:?}", s.fetch_add(bb(i128::MAX), SeqCst), s);

    // Carries across the two halves, from four threads.
    let n = Arc::new(AtomicU128::new(u64::MAX as u128 - 1000));
    let x = Arc::new(AtomicU128::new(0));
    let hs: Vec<_> = (0..4u128)
        .map(|t| {
            let (n, x) = (n.clone(), x.clone());
            std::thread::spawn(move || {
                for i in 0..20_000u128 {
                    n.fetch_add(3, SeqCst);
                    x.fetch_xor((i << 64 | i) << t, Relaxed);
                    let _ = n.try_update(SeqCst, Relaxed, |v| Some(v + (1 << 70)));
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    println!("{:#x} {:#x}", n.load(SeqCst), x.load(SeqCst));
}
