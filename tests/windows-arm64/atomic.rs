#![no_std]
#![feature(integer_atomics)]
use core::hint::black_box;
use core::sync::atomic::{AtomicU128, Ordering::*};
#[unsafe(no_mangle)]
pub extern "system" fn mainCRTStartup() -> u32 {
    let seed = black_box((1u128 << 90) | 0x1234);
    let counter = AtomicU128::new(seed);
    let prior = counter.fetch_add(9, SeqCst);
    let changed = counter.compare_exchange(seed + 9, seed + 4, AcqRel, Acquire);
    u32::from(prior != seed || changed != Ok(seed + 9) || counter.load(Acquire) != seed + 4)
}
