//! `ForgeAlloc` against the allocator of the system.
//!
//! ```sh
//! cargo bench -p forge-allocator-abi               # everything
//! cargo bench -p forge-allocator-abi -- bfs pair   # scenarios whose names contain one of these
//! ```
//!
//! Every measurement runs in a process of its own, so its memory is its own too.
//! The two allocators alternate. Both are called through the same functions that
//! are never inlined, like the functions that rustc puts in front of a global
//! allocator. The table has the median of all rounds, and the best one for a
//! machine that is busy with other work.

use forge_allocator_abi::ForgeAlloc;
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::{black_box, spin_loop};
use std::process::Command;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::time::Instant;

const ROUNDS: usize = 9;
const PAIRS: usize = 5_000_000;

#[inline(never)]
unsafe fn alloc<A: GlobalAlloc>(a: &A, size: usize, align: usize) -> *mut u8 {
    unsafe { a.alloc(Layout::from_size_align_unchecked(size, align)) }
}

#[inline(never)]
unsafe fn free<A: GlobalAlloc>(a: &A, block: *mut u8, size: usize, align: usize) {
    unsafe { a.dealloc(block, Layout::from_size_align_unchecked(size, align)) }
}

#[inline(never)]
unsafe fn realloc<A: GlobalAlloc>(a: &A, block: *mut u8, old: usize, new: usize) -> *mut u8 {
    unsafe { a.realloc(block, Layout::from_size_align_unchecked(old, 8), new) }
}

/// Writes the first word, as every program does with a new block.
unsafe fn touch(block: *mut u8, value: usize) {
    unsafe { block.cast::<usize>().write(value) };
}

/// One block at a time. The unit is a pair of calls.
fn pair<A: GlobalAlloc>(a: &A, size: usize) -> (f64, usize) {
    let count = PAIRS;
    let start = Instant::now();
    for i in 0..count {
        unsafe {
            let block = alloc(a, size, 8);
            touch(block, i);
            free(a, black_box(block), size, 8);
        }
    }
    (start.elapsed().as_nanos() as f64, count)
}

/// 256 live blocks of different sizes, replaced from the oldest on.
fn ring<A: GlobalAlloc>(a: &A) -> (f64, usize) {
    let sizes = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256];
    let mut slots = [(std::ptr::null_mut::<u8>(), 0); 256];
    let count = 2_500_000;
    let start = Instant::now();
    for i in 0..count {
        let slot = &mut slots[i % 256];
        let size = sizes[(i / 256) % sizes.len()];
        unsafe {
            if !slot.0.is_null() {
                free(a, slot.0, slot.1, 8);
            }
            *slot = (alloc(a, size, 8), size);
            touch(slot.0, i);
        }
    }
    (start.elapsed().as_nanos() as f64, count)
}

/// The allocations of one breadth first search on a small graph: `parent`, the queue and the path.
fn bfs<A: GlobalAlloc>(a: &A) -> (f64, usize) {
    let count = 250_000;
    let start = Instant::now();
    for i in 0..count {
        unsafe {
            let parent = alloc(a, 792, 8);
            parent.write_bytes(0xFF, 792);
            let mut queue = alloc(a, 32, 8);
            touch(queue, i);
            queue = realloc(a, queue, 32, 64);
            touch(queue, i);
            let mut path = alloc(a, 8, 8);
            touch(path, i);
            for (old, new) in [(8, 32), (32, 64), (64, 128), (128, 256)] {
                path = realloc(a, path, old, new);
                touch(path.add(old), i);
            }
            free(a, black_box(queue), 64, 8);
            free(a, black_box(parent), 792, 8);
            free(a, black_box(path), 256, 8);
        }
    }
    (start.elapsed().as_nanos() as f64, count)
}

/// Random replacement among 65 536 live blocks of mixed sizes.
fn churn<A: GlobalAlloc>(a: &A) -> (f64, usize) {
    let mut state = 42u64;
    let mut random = |n: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % n
    };
    let mut slots = vec![(std::ptr::null_mut::<u8>(), 0); 65536];
    let count = 2_000_000;
    let start = Instant::now();
    for i in 0..count {
        let size = match random(100) {
            0..65 => 1 + random(128),
            65..90 => 129 + random(896),
            90..98 => 1025 + random(7168),
            _ => 8193 + random(24576),
        };
        let slot = &mut slots[if i < 65536 { i } else { random(65536) }];
        unsafe {
            if !slot.0.is_null() {
                free(a, slot.0, slot.1, 8);
            }
            *slot = (alloc(a, size, 8), size);
            slot.0.write(1);
            slot.0.add(size - 1).write(1);
        }
    }
    (start.elapsed().as_nanos() as f64, count)
}

/// A million blocks, then all of them back in the same order.
fn burst<A: GlobalAlloc>(a: &A) -> (f64, usize) {
    let mut blocks = vec![std::ptr::null_mut::<u8>(); 1_000_000];
    let rounds = 2;
    let start = Instant::now();
    for _ in 0..rounds {
        for (i, block) in blocks.iter_mut().enumerate() {
            unsafe {
                *block = alloc(a, 64, 8);
                touch(*block, i);
            }
        }
        for block in &blocks {
            unsafe { free(a, *block, 64, 8) };
        }
    }
    (start.elapsed().as_nanos() as f64, rounds * blocks.len())
}

/// One large block at a time, with a write to each page.
fn large<A: GlobalAlloc>(a: &A, size: usize) -> (f64, usize) {
    let count = 2_000;
    let start = Instant::now();
    for _ in 0..count {
        unsafe {
            let block = alloc(a, size, 8);
            for page in (0..size).step_by(4096) {
                block.add(page).write(1);
            }
            free(a, black_box(block), size, 8);
        }
    }
    (start.elapsed().as_nanos() as f64, count)
}

/// Spins for a short time, and lets other threads run then.
fn wait(ready: impl Fn() -> bool) {
    let mut spins = 0;
    while !ready() {
        spins += 1;
        if spins < 1000 {
            spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

/// A bounded queue for one producer and one consumer.
struct Queue {
    slots: Box<[AtomicPtr<u8>]>,
    head: Line,
    tail: Line,
}

#[repr(align(128))]
#[derive(Default)]
struct Line(AtomicUsize);

const QUEUE: usize = 4096;

impl Queue {
    fn new() -> Self {
        let slots = (0..QUEUE).map(|_| AtomicPtr::default()).collect();
        Self {
            slots,
            head: Line::default(),
            tail: Line::default(),
        }
    }

    fn send(&self, block: *mut u8) {
        let tail = self.tail.0.load(Ordering::Relaxed);
        wait(|| tail - self.head.0.load(Ordering::Acquire) != QUEUE);
        self.slots[tail % QUEUE].store(block, Ordering::Relaxed);
        self.tail.0.store(tail + 1, Ordering::Release);
    }

    fn receive(&self) -> *mut u8 {
        let head = self.head.0.load(Ordering::Relaxed);
        wait(|| self.tail.0.load(Ordering::Acquire) != head);
        let block = self.slots[head % QUEUE].load(Ordering::Relaxed);
        self.head.0.store(head + 1, Ordering::Release);
        block
    }
}

/// Every block is created by one thread and freed by another one.
fn transfer<A: GlobalAlloc + Sync>(a: &A, pairs: usize) -> (f64, usize) {
    let count = 1_000_000;
    let queues: Vec<Queue> = (0..pairs).map(|_| Queue::new()).collect();
    let start = Instant::now();
    std::thread::scope(|scope| {
        for queue in &queues {
            scope.spawn(move || {
                for i in 0..count {
                    unsafe {
                        let block = alloc(a, 64, 8);
                        touch(block, i);
                        queue.send(block);
                    }
                }
            });
            scope.spawn(move || {
                for i in 0..count {
                    let block = queue.receive();
                    unsafe {
                        assert_eq!(block.cast::<usize>().read(), i);
                        free(a, block, 64, 8);
                    }
                }
            });
        }
    });
    (start.elapsed().as_nanos() as f64, pairs * count)
}

/// Independent threads with pairs of calls.
fn parallel<A: GlobalAlloc + Sync>(a: &A, threads: usize) -> (f64, usize) {
    let start = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| pair(a, 64));
        }
    });
    (start.elapsed().as_nanos() as f64, threads * PAIRS)
}

type Scenario<A> = (&'static str, fn(&A) -> (f64, usize));

fn scenarios<A: GlobalAlloc + Sync>() -> Vec<Scenario<A>> {
    vec![
        ("pair_8", |a| pair(a, 8)),
        ("pair_16", |a| pair(a, 16)),
        ("pair_32", |a| pair(a, 32)),
        ("pair_64", |a| pair(a, 64)),
        ("pair_128", |a| pair(a, 128)),
        ("pair_256", |a| pair(a, 256)),
        ("ring_256_blocks", ring),
        ("bfs_trace", bfs),
        ("churn_mixed", churn),
        ("burst_64", burst),
        ("large_64k", |a| large(a, 64 << 10)),
        ("large_1m", |a| large(a, 1 << 20)),
        ("transfer_1_pair", |a| transfer(a, 1)),
        ("transfer_4_pairs", |a| transfer(a, 4)),
        ("parallel_8_threads", |a| parallel(a, 8)),
    ]
}

/// The highest memory of this process so far, in bytes.
#[cfg(target_os = "linux")]
fn peak_memory() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = status.lines().find_map(|line| line.strip_prefix("VmHWM:"));
    line.and_then(|line| line.trim().trim_end_matches(" kB").parse::<u64>().ok())
        .unwrap_or(0)
        * 1024
}

#[cfg(target_os = "macos")]
fn peak_memory() -> u64 {
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
    }
    let mut usage = [0; 18];
    // SAFETY: `struct rusage` is 144 bytes. `ru_maxrss` follows two `timeval` of 16 bytes.
    unsafe { getrusage(0, &mut usage) };
    usage[4] as u64
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn peak_memory() -> u64 {
    0
}

/// Runs one scenario in this process and prints nanoseconds for one unit and the added memory.
fn child<A: GlobalAlloc + Sync>(a: &A, name: &str) {
    let before = peak_memory();
    let (_, run) = scenarios::<A>()
        .into_iter()
        .find(|(other, _)| *other == name)
        .unwrap();
    let (nanos, units) = run(a);
    println!("{} {}", nanos / units as f64, peak_memory() - before);
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|arg| !arg.starts_with("--"))
        .collect();
    match &args[..] {
        [child_flag, which, name] if child_flag == "child" => {
            return match which.as_str() {
                "forge" => child(&ForgeAlloc, name),
                _ => child(&System, name),
            };
        }
        _ => {}
    }
    let program = std::env::current_exe().unwrap();
    println!(
        "| scenario | ForgeAlloc | system | ratio | best ForgeAlloc | best system | best ratio \
         | ForgeAlloc memory | system memory |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    for (name, _) in scenarios::<System>() {
        if !args.is_empty() && !args.iter().any(|arg| name.contains(arg.as_str())) {
            continue;
        }
        let mut results = [(); 2].map(|()| (Vec::new(), Vec::new()));
        for round in 0..ROUNDS * 2 {
            // forge, system, system, forge, ...
            let which = (round / 2 + round) % 2;
            let output = Command::new(&program)
                .args(["child", ["forge", "system"][which], name])
                .output()
                .unwrap();
            assert!(output.status.success(), "{name} failed");
            let text = String::from_utf8(output.stdout).unwrap();
            let (time, memory) = text.trim().split_once(' ').unwrap();
            results[which].0.push(time.parse::<f64>().unwrap());
            results[which].1.push(memory.parse::<f64>().unwrap());
        }
        let [(forge, forge_memory), (system, system_memory)] = &mut results;
        // `median` sorts, so the best is first then.
        let (forge, system) = ((median(forge), forge[0]), (median(system), system[0]));
        let mib = |values: &mut Vec<f64>| median(values) / (1 << 20) as f64;
        println!(
            "| {name} | {:.2} ns | {:.2} ns | {:.2}x | {:.2} ns | {:.2} ns | {:.2}x \
             | {:.2} MiB | {:.2} MiB |",
            forge.0,
            system.0,
            system.0 / forge.0,
            forge.1,
            system.1,
            system.1 / forge.1,
            mib(forge_memory),
            mib(system_memory),
        );
    }
}
