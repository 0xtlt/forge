//! The allocator on the real operating system: every class, and many threads.
//!
//! The test harness uses the system's allocator. So after the threads are gone and everything is
//! free, the domain must be empty.

use forge_allocator_abi::ForgeAlloc;
use forge_allocator_core::{CLASS_COUNT, class_stride};
use std::alloc::{GlobalAlloc, Layout};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread;

static FORGE: ForgeAlloc = ForgeAlloc::new();
const POISON: u8 = 0xA5;

/// The tests share one domain, and each one checks that it is empty at the end.
fn alone() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

fn assert_empty() {
    FORGE.collect_thread(true);
    FORGE.collect_domain(true);
    let stats = FORGE.stats();
    assert_eq!(
        (stats.used_bytes, stats.cold_bytes, stats.large_blocks),
        (0, 0, 0),
        "{stats:?}"
    );
    assert_eq!(stats.segments, 0, "{stats:?}");
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n
    }

    fn layout(&mut self) -> Layout {
        let size = 1 + match self.below(100) {
            0..70 => self.below(128),
            70..92 => self.below(1024),
            92..98 => self.below(8192),
            98 => self.below(32768),
            _ => self.below(200_000),
        };
        let align = if self.below(10) == 0 {
            1 << self.below(13)
        } else {
            8
        };
        Layout::from_size_align(size, align).unwrap()
    }
}

/// A block whose contents follow from its address and size.
struct Block(*mut u8, Layout);
// SAFETY: the only pointer to the block moves with it.
unsafe impl Send for Block {}

impl Block {
    fn new(layout: Layout, zeroed: bool) -> Self {
        let start = unsafe {
            match zeroed {
                true => FORGE.alloc_zeroed(layout),
                false => FORGE.alloc(layout),
            }
        };
        assert!(!start.is_null());
        assert_eq!(start.addr() % layout.align(), 0);
        if zeroed {
            let bytes = unsafe { std::slice::from_raw_parts(start, layout.size()) };
            assert!(
                bytes.iter().all(|byte| *byte == 0),
                "{layout:?} is not zero"
            );
        }
        let block = Self(start, layout);
        block.fill();
        block
    }

    fn seal(&self) -> u8 {
        (self.0.addr() >> 3) as u8 ^ self.1.size() as u8
    }

    fn fill(&self) {
        unsafe { self.0.write_bytes(self.seal(), self.1.size()) };
    }

    fn check(&self, seal: u8, size: usize) {
        let bytes = unsafe { std::slice::from_raw_parts(self.0, size) };
        assert!(
            bytes.iter().all(|byte| *byte == seal),
            "{:?} changed",
            self.1
        );
    }

    fn resize(&mut self, size: usize) {
        let (seal, old) = (self.seal(), self.1.size());
        self.0 = unsafe { FORGE.realloc(self.0, self.1, size) };
        assert!(!self.0.is_null());
        assert_eq!(self.0.addr() % self.1.align(), 0);
        self.1 = Layout::from_size_align(size, self.1.align()).unwrap();
        self.check(seal, old.min(size));
        self.fill();
    }

    fn free(self) {
        self.check(self.seal(), self.1.size());
        unsafe {
            self.0.write_bytes(POISON, self.1.size());
            FORGE.dealloc(self.0, self.1);
        }
    }
}

#[test]
fn sizes_around_every_class_with_every_alignment() {
    let _alone = alone();
    let edges = (0..CLASS_COUNT)
        .map(class_stride)
        .chain([40960, 65536, 1 << 20, 3 << 20]);
    for edge in edges {
        for shift in 0..=16 {
            let blocks: Vec<Block> = (edge - 1..=edge + 1)
                .flat_map(|size| [(size, false), (size, true)])
                .map(|(size, zeroed)| {
                    Block::new(Layout::from_size_align(size, 1 << shift).unwrap(), zeroed)
                })
                .collect();
            for (index, mut block) in blocks.into_iter().enumerate() {
                if index % 2 == 0 {
                    block.resize(edge / 3 + 1);
                    block.resize(edge * 2);
                }
                block.free();
            }
        }
    }
    assert_empty();
}

#[test]
fn collecting_between_live_neighbors_preserves_independent_reservations() {
    let _alone = alone();
    for size in [64 << 10, 1 << 20] {
        let layout = Layout::from_size_align(size, 4096).unwrap();
        let blocks: Vec<_> = (0..(4 << 20) / size)
            .map(|_| Block::new(layout, false))
            .collect();
        let mut live = Vec::new();
        for (i, block) in blocks.into_iter().enumerate() {
            if i % 2 == 0 {
                block.free()
            } else {
                live.push(block)
            }
        }
        FORGE.collect_domain(true);
        for mut block in live {
            block.resize(size * 2);
            block.resize(size / 2);
            block.free();
        }
        let fresh: Vec<_> = (0..(4 << 20) / size)
            .map(|_| Block::new(layout, true))
            .collect();
        for block in fresh {
            block.free();
        }
        assert_empty();
    }
}

#[test]
fn requests_without_size() {
    let _alone = alone();
    for shift in 0..=16 {
        let empty = Layout::from_size_align(0, 1 << shift).unwrap();
        unsafe {
            for block in [FORGE.alloc(empty), FORGE.alloc_zeroed(empty)] {
                assert!(!block.is_null());
                assert_eq!(block.addr() % empty.align(), 0);
                FORGE.dealloc(block, empty);
            }
            let block = FORGE.realloc(FORGE.alloc(empty), empty, 100);
            block.write_bytes(1, 100);
            let full = Layout::from_size_align(100, empty.align()).unwrap();
            let block = FORGE.realloc(block, full, 0);
            assert!(!block.is_null());
            FORGE.dealloc(block, empty);
        }
    }
    assert_empty();
}

/// `threads` threads replace random blocks. A share of the blocks is freed by another thread.
fn exchange(threads: usize, remote_percent: usize, steps: usize) {
    let (senders, receivers): (Vec<Sender<Block>>, Vec<Receiver<Block>>) =
        (0..threads).map(|_| channel()).unzip();
    let workers: Vec<_> = receivers
        .into_iter()
        .enumerate()
        .map(|(id, receiver)| {
            let senders = senders.clone();
            thread::spawn(move || {
                let mut rng = Rng(id as u64 * 7919 + remote_percent as u64);
                let mut own: Vec<Block> = Vec::new();
                for step in 0..steps {
                    let layout = rng.layout();
                    let mut block = Block::new(layout, step % 4 == 0);
                    if step % 8 == 0 {
                        block.resize(rng.layout().size());
                    }
                    if rng.below(100) < remote_percent {
                        let other = (id + 1 + rng.below(threads.max(2) - 1)) % threads;
                        senders[other].send(block).unwrap();
                    } else if own.len() < 500 {
                        own.push(block);
                    } else {
                        let slot = rng.below(own.len());
                        std::mem::replace(&mut own[slot], block).free();
                    }
                    receiver.try_iter().for_each(Block::free);
                }
                drop(senders);
                own.into_iter().for_each(Block::free);
                receiver.iter().for_each(Block::free);
            })
        })
        .collect();
    drop(senders);
    workers
        .into_iter()
        .for_each(|worker| worker.join().unwrap());
    assert_empty();
}

#[test]
fn threads_free_blocks_of_other_threads() {
    let _alone = alone();
    for threads in [1, 2, 4, 8] {
        for remote_percent in [0, 50, 100] {
            exchange(threads, remote_percent, 20_000);
        }
    }
}

#[test]
fn one_producer_with_many_consumers_stays_bounded() {
    let _alone = alone();
    let layout = Layout::from_size_align(64, 8).unwrap();
    let mut highest = 0;
    for _ in 0..4 {
        let (senders, consumers): (Vec<_>, Vec<_>) = (0..7)
            .map(|_| {
                let (sender, receiver) = std::sync::mpsc::sync_channel::<Block>(64);
                (
                    sender,
                    thread::spawn(move || receiver.iter().for_each(Block::free)),
                )
            })
            .unzip();
        for step in 0..100_000 {
            senders[step % senders.len()]
                .send(Block::new(layout, false))
                .unwrap();
        }
        highest = highest.max(FORGE.stats().used_bytes);
        drop(senders);
        consumers
            .into_iter()
            .for_each(|consumer| consumer.join().unwrap());
    }
    // 6 MB of blocks went through each round, and no more than 64 for each consumer wait.
    assert!(highest <= 2 << 20, "{highest} bytes in use");
    assert_empty();
}

#[test]
fn concurrent_returns_of_adjacent_slots_during_refill() {
    let _alone = alone();
    let layout = Layout::from_size_align(64, 8).unwrap();
    // Interleave slots from the same words among different freeing threads.
    // The owner continues to allocate while they publish the previous batch.
    thread::scope(|scope| {
        // A scope can finish before thread-local destructors have run.
        // Join each worker so its allocator exit hook precedes assert_empty.
        let mut workers = Vec::new();
        let senders: Vec<_> = (0..8)
            .map(|_| {
                let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<Block>>(1);
                workers.push(scope.spawn(move || {
                    for batch in rx {
                        for block in batch {
                            block.free();
                        }
                    }
                }));
                tx
            })
            .collect();
        for _ in 0..32 {
            let mut batches: [Vec<Block>; 8] = std::array::from_fn(|_| Vec::with_capacity(256));
            for _ in 0..256 {
                for batch in &mut batches {
                    batch.push(Block::new(layout, true));
                }
            }
            for (tx, batch) in senders.iter().zip(batches) {
                tx.send(batch).unwrap();
            }
        }
        drop(senders);
        for worker in workers {
            worker.join().unwrap();
        }
    });
    assert_empty();
}

#[test]
fn blocks_outlive_short_threads() {
    let _alone = alone();
    let mut kept: Vec<Block> = Vec::new();
    let mut segments = Vec::new();
    for round in 0..1200 {
        let old = kept
            .len()
            .checked_sub(400)
            .map(|_| kept.drain(..10).collect::<Vec<_>>());
        kept.extend(
            thread::spawn(move || {
                let mut rng = Rng(round);
                let new = (0..10)
                    .map(|step| Block::new(rng.layout(), step % 2 == 0))
                    .collect::<Vec<_>>();
                (0..100).for_each(|_| Block::new(rng.layout(), false).free());
                old.into_iter().flatten().for_each(Block::free);
                new
            })
            .join()
            .unwrap(),
        );
        segments.push(FORGE.stats().segments);
    }
    // The number of live blocks is constant from round 40 on, so the memory must be too.
    let early = segments[100..300].iter().max().unwrap();
    let late = segments[1000..].iter().max().unwrap();
    assert!(late <= &(early + 1), "{early} segments became {late}");
    kept.into_iter().for_each(Block::free);
    assert_empty();
}

#[cfg(unix)]
#[test]
fn exit_hooks_that_run_late_can_allocate() {
    use std::ffi::{c_int, c_void};
    #[cfg(target_os = "macos")]
    type Key = std::ffi::c_ulong;
    #[cfg(not(target_os = "macos"))]
    type Key = std::ffi::c_uint;
    unsafe extern "C" {
        fn pthread_key_create(
            key: *mut Key,
            hook: Option<unsafe extern "C" fn(*mut c_void)>,
        ) -> c_int;
        fn pthread_setspecific(key: Key, value: *const c_void) -> c_int;
    }
    /// Frees a block from before, then uses new ones. Some of these hooks run after the thread
    /// lost its heap.
    unsafe extern "C" fn hook(block: *mut c_void) {
        let layout = Layout::from_size_align(48, 8).unwrap();
        Block(block.cast(), layout).free();
        let mut rng = Rng(block.addr() as u64);
        for _ in 0..100 {
            Block::new(rng.layout(), true).free();
        }
    }

    let _alone = alone();
    let keys: Vec<Key> = (0..8)
        .map(|_| {
            let mut key = 0;
            assert_eq!(unsafe { pthread_key_create(&mut key, Some(hook)) }, 0);
            key
        })
        .collect();
    for _ in 0..50 {
        let keys = keys.clone();
        thread::spawn(move || {
            for key in keys {
                let block = Block::new(Layout::from_size_align(48, 8).unwrap(), false);
                assert_eq!(unsafe { pthread_setspecific(key, block.0.cast()) }, 0);
            }
        })
        .join()
        .unwrap();
    }
    assert_empty();
}

#[cfg(not(feature = "hardened"))]
#[test]
fn cache_hits_leave_spare_room_for_other_threads() {
    let _guard = alone();
    const MIB: usize = 1 << 20;
    let layout = Layout::from_size_align(MIB, 8).unwrap();
    let phase = std::sync::Barrier::new(25);
    thread::scope(|s| {
        let mut workers = Vec::new();
        for id in 0..24 {
            let phase = &phase;
            workers.push(s.spawn(move || {
                // Fill the 16 MiB budget, then hold all 16 blocks live again.
                if id < 16 {
                    Block::new(layout, false).free();
                }
                phase.wait();
                let live = (id < 16).then(|| Block::new(layout, false));
                phase.wait();
                // Require eight distinct blocks even when workers can reuse
                // one another's shared returns.
                let extra = (id >= 16).then(|| Block::new(layout, false));
                phase.wait();
                if let Some(block) = extra {
                    block.free();
                }
                // Keep all workers attached until the main thread samples the caches.
                phase.wait();
                phase.wait();
                if let Some(block) = live {
                    block.free();
                }
            }));
        }
        for _ in 0..4 {
            phase.wait();
        }
        let stats = FORGE.stats();
        phase.wait();
        assert_eq!((stats.large_blocks, stats.used_bytes), (16, 16 * MIB));
        assert_eq!(stats.cold_bytes, 8 * MIB);
        for worker in workers {
            worker.join().unwrap();
        }
    });
    assert_empty();
}

#[cfg(not(feature = "hardened"))]
#[test]
fn domain_collection_races_large_cache_reuse_and_exit() {
    let _guard = alone();
    let ready = std::sync::Barrier::new(9);
    thread::scope(|s| {
        let mut workers = Vec::new();
        for id in 0..8 {
            let ready = &ready;
            workers.push(s.spawn(move || unsafe {
                ready.wait();
                for i in 0..512 {
                    let bytes = (64 << 10) << ((i + id) % 5);
                    let layout = Layout::from_size_align(bytes, 4096).unwrap();
                    let p = FORGE.alloc(layout);
                    assert!(!p.is_null());
                    p.write(id as u8);
                    p.add(bytes - 1).write(i as u8);
                    assert_eq!(p.read(), id as u8);
                    assert_eq!(p.add(bytes - 1).read(), i as u8);
                    FORGE.dealloc(p, layout);
                }
            }));
        }
        ready.wait();
        for _ in 0..64 {
            FORGE.collect_domain(true);
            thread::yield_now();
        }
        for worker in workers {
            worker.join().unwrap();
        }
    });
    let stats = FORGE.stats();
    assert_eq!((stats.large_blocks, stats.used_bytes), (0, 0));
    assert_empty();
}

#[cfg(not(feature = "hardened"))]
#[test]
fn remote_batches_race_collection_and_issuing_thread_exit() {
    let _guard = alone();
    let layout = Layout::from_size_align(64 << 10, 8).unwrap();
    let start = std::sync::Barrier::new(9);
    thread::scope(|s| {
        let mut workers = Vec::new();
        for _ in 0..4 {
            let start = &start;
            let (send, receive) = std::sync::mpsc::sync_channel::<Block>(32);
            workers.push(s.spawn(move || {
                start.wait();
                for i in 0..256 {
                    send.send(Block::new(layout, i % 17 == 0)).unwrap();
                }
            }));
            workers.push(s.spawn(move || {
                start.wait();
                receive.iter().for_each(Block::free);
            }));
        }
        start.wait();
        for _ in 0..64 {
            FORGE.collect_domain(true);
            thread::yield_now();
        }
        for worker in workers {
            worker.join().unwrap();
        }
    });
    let stats = FORGE.stats();
    assert_eq!((stats.large_blocks, stats.used_bytes), (0, 0));
    assert!(stats.cold_bytes <= 16 << 20);
    assert_empty();
}
