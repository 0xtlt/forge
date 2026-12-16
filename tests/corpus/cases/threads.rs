//! deps: rayon = "1"
//! deps: crossbeam-channel = "0.5"
//! deps: crossbeam-utils = "0.8"
//! deps: parking_lot = "0.12"
//! deps: once_cell = "1"
//! deps: lazy_static = "1"
//! deps: dashmap = "6"
//! deps: thread_local = "1"
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static TABLE: once_cell::sync::Lazy<Vec<u64>> = once_cell::sync::Lazy::new(|| (0..1000u64).map(|i| i * i % 997).collect());
lazy_static::lazy_static! {
    static ref NAMES: Vec<String> = (0..10).map(|i| format!("worker-{i}")).collect();
}

fn collatz(mut n: u64) -> u32 {
    let mut steps = 0;
    while n != 1 {
        n = if n % 2 == 0 { n / 2 } else { 3 * n + 1 };
        steps += 1;
    }
    steps
}

fn main() {
    let total: u64 = (1..200_000u64).into_par_iter().map(|n| collatz(n) as u64).sum();
    let best = (1..200_000u64).into_par_iter().map(|n| (collatz(n), n)).max().unwrap();
    println!("collatz {total} {best:?}");
    let mut v: Vec<u64> = (0..300_000u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 20).collect();
    v.par_sort_unstable();
    println!("sorted {} {} {}", v[0], v[v.len() / 2], v.windows(2).all(|w| w[0] <= w[1]));
    let words: Vec<String> = (0..5000).map(|i| format!("w{}", i % 137)).collect();
    let lens: usize = words.par_iter().map(|w| w.len()).sum();
    let (even, odd): (Vec<usize>, Vec<usize>) = (0..1000usize).into_par_iter().partition(|x| x % 2 == 0);
    println!("{lens} {} {} {}", even.len(), odd.iter().sum::<usize>(), TABLE.par_iter().sum::<u64>());

    let (tx, rx) = crossbeam_channel::bounded::<(usize, u64)>(8);
    let counter = Arc::new(AtomicU64::new(0));
    let shared = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let rw = Arc::new(parking_lot::RwLock::new(0u64));
    let map = Arc::new(dashmap::DashMap::new());
    let tls = Arc::new(thread_local::ThreadLocal::new());
    crossbeam_utils::thread::scope(|s| {
        for w in 0..6usize {
            let (tx, counter, shared, rw, map, tls) = (tx.clone(), counter.clone(), shared.clone(), rw.clone(), map.clone(), tls.clone());
            s.spawn(move |_| {
                let cell = tls.get_or(|| std::cell::Cell::new(0u64));
                for i in 0..2000u64 {
                    counter.fetch_add(i, Ordering::Relaxed);
                    cell.set(cell.get() + 1);
                    if i % 500 == 0 {
                        shared.lock().push((w, i));
                        *rw.write() += i;
                    }
                    *map.entry(i % 16).or_insert(0u64) += 1;
                    if i % 400 == 0 {
                        tx.send((w, i * w as u64)).unwrap();
                    }
                }
            });
        }
        drop(tx);
        let mut got: Vec<(usize, u64)> = rx.iter().collect();
        got.sort();
        println!("chan {} {:?}", got.len(), &got[..4]);
    })
    .unwrap();
    let mut sh = shared.lock().clone();
    sh.sort();
    let mut m: Vec<(u64, u64)> = map.iter().map(|e| (*e.key(), *e.value())).collect();
    m.sort();
    let tls = Arc::try_unwrap(tls).unwrap();
    println!("{} {} {} {:?}", counter.load(Ordering::SeqCst), sh.len(), *rw.read(), &m[..3]);
    println!("{} {}", tls.into_iter().map(|c| c.get()).sum::<u64>(), NAMES.join("/").len());
}
