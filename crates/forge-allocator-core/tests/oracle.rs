//! Random operations against an independent record of every block.

mod common;

use common::*;
use forge_allocator_core::heap::{MAX_ACTIVE, MAX_ACTIVE_BYTES, MAX_ACTIVE_MEDIUM};
use forge_allocator_core::{Domain, ThreadHeap};
use std::collections::BTreeMap;
use std::rc::Rc;

const POISON: u8 = 0xA5;

#[derive(Clone, Copy)]
struct Block {
    start: *mut u8,
    size: usize,
    align: usize,
    seed: u64,
}

impl Block {
    fn byte(&self, index: usize) -> u8 {
        (self.seed.wrapping_mul(index as u64 | 1) >> 32) as u8
    }

    /// Positions that a check visits: all of them in small blocks, and the ends of every page in
    /// large ones.
    fn positions(size: usize) -> impl Iterator<Item = usize> {
        let all = size <= 64 << 10 || cfg!(miri);
        (0..size)
            .step_by(STRIDE)
            .filter(move |i| all || i % 4096 < 8 || i % 4096 >= 4088 || *i + 8 >= size)
    }

    fn fill(&self) {
        for index in Self::positions(self.size) {
            unsafe { self.start.add(index).write(self.byte(index)) };
        }
    }

    /// Checks the first `size` bytes.
    fn check(&self, start: *mut u8, size: usize) {
        for index in Self::positions(self.size).take_while(|index| *index < size) {
            let found = unsafe { start.add(index).read() };
            assert_eq!(
                found,
                self.byte(index),
                "byte {index} of {} changed",
                self.size
            );
        }
    }
}

struct World {
    domain: Rc<Domain<Sim>>,
    heaps: Vec<*mut ThreadHeap>,
    live: Vec<Block>,
    /// End of each block by its start.
    ranges: BTreeMap<usize, usize>,
    rng: Rng,
    /// Allocations with a reservation of their own, of 1000.
    large: usize,
    failed: usize,
}

impl World {
    fn new(machine: Machine, seed: u64, threads: usize) -> Self {
        // Not a `Box`: a domain must not be borrowed as unique while it is in use.
        let domain = Rc::new(Domain::new(Sim::new(machine)));
        let heaps = (0..threads).map(|_| domain.create_heap()).collect();
        let (live, ranges) = (Vec::new(), BTreeMap::new());
        Self {
            domain,
            heaps,
            live,
            ranges,
            rng: Rng(seed),
            large: 6,
            failed: 0,
        }
    }

    fn sim(&self) -> &Sim {
        self.domain.os()
    }

    /// The heap of a random thread. Sometimes a thread without state.
    fn heap(&mut self) -> *mut ThreadHeap {
        let index = self.rng.within(0, self.heaps.len() * 8);
        match self.heaps.get(index % self.heaps.len().max(1)) {
            Some(heap) if index != 0 && !heap.is_null() => *heap,
            _ => ThreadHeap::detached(),
        }
    }

    fn layout(&mut self) -> (usize, usize) {
        if self.rng.within(0, 999) < self.large {
            return (self.rng.within(32769, 1 << 20), 1 << self.rng.within(0, 16));
        }
        let size = match self.rng.within(0, 999) {
            0..650 => self.rng.within(1, 128),
            650..900 => self.rng.within(129, 1024),
            900..975 => self.rng.within(1025, 8192),
            _ => self.rng.within(8193, 32768),
        };
        let align = match self.rng.within(0, 99) {
            0..70 => 8,
            70..90 => 16,
            90..97 => 64,
            97..99 => 256,
            _ => 1 << self.rng.within(0, 16),
        };
        (size, align)
    }

    fn insert(&mut self, block: Block) {
        let (start, end) = (block.start.addr(), block.start.addr() + block.size);
        assert_eq!(start % block.align, 0);
        assert!(unsafe { self.domain.usable_size(block.start) } >= block.size);
        self.sim().assert_usable(block.start, block.size);
        let before = self.ranges.range(..end).next_back();
        assert!(
            before.is_none_or(|(_, last)| *last <= start),
            "blocks overlap"
        );
        self.ranges.insert(start, end);
        block.fill();
        self.live.push(block);
    }

    fn remove(&mut self, index: usize) -> Block {
        let block = self.live.swap_remove(index);
        self.ranges.remove(&block.start.addr());
        block
    }

    fn alloc(&mut self) {
        let heap = self.heap();
        let (size, align) = self.layout();
        let zeroed = self.rng.chance(25);
        self.alloc_layout(heap, size, align, zeroed);
    }

    fn alloc_layout(&mut self, heap: *mut ThreadHeap, size: usize, align: usize, zeroed: bool) {
        let start = unsafe {
            match zeroed {
                true => self.domain.alloc_zeroed(heap, size, align),
                false => self.domain.alloc(heap, size, align),
            }
        };
        if start.is_null() {
            self.failed += 1;
            return;
        }
        if zeroed {
            let bytes = unsafe { std::slice::from_raw_parts(start, size) };
            assert!(
                bytes.iter().step_by(STRIDE).all(|byte| *byte == 0),
                "a zeroed block of {size} is not zero"
            );
        }
        let seed = self.rng.next();
        self.insert(Block {
            start,
            size,
            align,
            seed,
        });
    }

    fn free(&mut self, index: usize) {
        let heap = self.heap();
        let block = self.remove(index);
        block.check(block.start, block.size);
        unsafe {
            block.start.write_bytes(POISON, block.size);
            match self.rng.chance(70) {
                true => self
                    .domain
                    .free_sized(heap, block.start, block.size, block.align),
                false => self.domain.free(heap, block.start),
            }
        }
    }

    fn resize(&mut self, index: usize) {
        let heap = self.heap();
        let old = self.live[index];
        let size = match self.rng.within(0, 3) {
            0 => (old.size / self.rng.within(1, 100)).max(1),
            1 => old.size + self.rng.within(0, old.size.min(1 << 19)),
            2 => old.size * 2 % (4 << 20) + 1,
            _ => self.layout().0,
        };
        let start = unsafe {
            match self.rng.within(0, 3) {
                0 => match self.domain.resize_in_place(old.start, size) {
                    true => old.start,
                    false => std::ptr::null_mut(),
                },
                1 => self.domain.remap(old.start, old.align, size),
                _ => self
                    .domain
                    .realloc(heap, old.start, old.size, old.align, size),
            }
        };
        if start.is_null() {
            old.check(old.start, old.size);
            self.failed += 1;
            return;
        }
        old.check(start, old.size.min(size));
        self.remove(index);
        let seed = self.rng.next();
        self.insert(Block {
            start,
            size,
            seed,
            ..old
        });
    }

    fn step(&mut self, target: usize) {
        let index = match self.live.len() {
            0 => return self.alloc(),
            len => self.rng.within(0, len - 1),
        };
        // Drifts towards `target` live blocks.
        let grow = if self.live.len() < target { 55 } else { 25 };
        match self.rng.within(0, 999) {
            0..5 => {
                let force = self.rng.chance(20);
                let heap = self.heap();
                unsafe { self.domain.collect_thread(heap, force) };
            }
            5..8 => {
                let force = self.rng.chance(20);
                self.domain.collect_domain(force);
            }
            8..12 if !self.heaps.is_empty() => {
                // One thread ends, and another one starts.
                let index = self.rng.within(0, self.heaps.len() - 1);
                if !self.heaps[index].is_null() {
                    unsafe { self.domain.release_heap(self.heaps[index]) };
                }
                self.heaps[index] = self.domain.create_heap();
            }
            12..40 => {
                let ms = self.rng.within(0, 20) as u64;
                self.sim().advance(ms);
            }
            40..200 => self.resize(index),
            roll if (roll - 200) / 8 < grow => self.alloc(),
            _ => self.free(index),
        }
    }

    /// Recounts every page. Its live blocks and those with their own reservation are all there are.
    fn audit(&self) {
        let totals = unsafe { self.domain.audit() }.expect("a page breaks its equation");
        assert_eq!(
            totals.blocks,
            totals.unreserved + totals.local_free + totals.out
        );
        let stats = self.domain.stats();
        assert_eq!(totals.live() + stats.large_blocks, self.live.len());
        // What each thread keeps, and what all of them keep together.
        let threads = self.heaps.len();
        assert!(totals.active_pages <= MAX_ACTIVE * threads);
        assert!(totals.active_medium <= MAX_ACTIVE_MEDIUM * threads);
        assert!(totals.active_bytes <= MAX_ACTIVE_BYTES * threads);
        assert!(
            stats.cold_bytes <= (stats.used_bytes / 8).max(512 << 10) + (4 << 20),
            "{stats:?}"
        );
    }

    /// Frees everything. Only descriptors can remain.
    fn finish(mut self) {
        self.sim().fault.set(Fault::Never);
        while let Some(last) = self.live.len().checked_sub(1) {
            self.free(last);
        }
        self.audit();
        for heap in std::mem::take(&mut self.heaps) {
            if !heap.is_null() {
                unsafe { self.domain.release_heap(heap) };
            }
        }
        self.domain.collect_domain(true);
        let stats = self.domain.stats();
        assert_eq!(
            (stats.segments, stats.used_bytes, stats.cold_bytes),
            (0, 0, 0),
            "{stats:?}"
        );
        assert_eq!(stats.large_blocks, 0);
        assert_eq!(self.sim().mapped(), stats.metadata_bytes);
    }
}

const SEEDS: [u64; 8] = [1, 42, 4141, 13441, 65537, 7, 99, 123_456_789];
/// Miri runs a thousand times slower.
const STEPS: usize = if cfg!(miri) { 300 } else { 100_000 };
const AUDITS: usize = if cfg!(miri) { 6 } else { 100 };

fn random_operations(machine: Machine, seeds: &[u64]) {
    let seeds = if cfg!(miri) { &seeds[..1] } else { seeds };
    let run = |seed| {
        let mut world = World::new(machine, seed, 3);
        for step in 0..STEPS {
            // Waves: memory must come back after each one.
            let target = if step / (STEPS / 5) % 2 == 0 {
                3000
            } else {
                200
            };
            world.step(target);
            if step % (STEPS / AUDITS) == 0 {
                world.audit();
            }
        }
        assert_eq!(world.sim().faults.get(), 0);
        world.finish();
    };
    // Every seed has its own domain, so the seeds can run side by side.
    std::thread::scope(|scope| {
        for seed in seeds {
            scope.spawn(move || run(*seed));
        }
    });
}

#[test]
fn random_operations_linux() {
    random_operations(LINUX, &SEEDS);
}

#[test]
fn random_operations_linux_64k_pages() {
    random_operations(LINUX_64K, &SEEDS[..3]);
}

#[test]
fn random_operations_macos() {
    random_operations(MACOS, &SEEDS[..4]);
}

#[test]
fn random_operations_windows() {
    random_operations(WINDOWS, &SEEDS[..4]);
}

#[test]
fn random_operations_strict() {
    random_operations(STRICT, &SEEDS[..3]);
}

/// A short program that reaches every path with a call that can fail.
fn script(machine: Machine, seed: u64, fault: Fault) -> World {
    let mut world = World::new(machine, seed, 0);
    world.large = 250;
    world.sim().calls.set(0);
    world.sim().fault.set(fault);
    for _ in 0..2 {
        let heap = world.domain.create_heap();
        world.heaps.push(heap);
    }
    // Exercise group reservation, its individual fallback and partial collection
    // under the same fault sweep as the random operations.
    #[cfg(not(feature = "hardened"))]
    if machine.group_limit != 0 {
        let heap = world.heaps[0];
        if !heap.is_null() {
            // Keep the prefix live so the last request misses the lane
            // cache and starts a group at the 16 MiB threshold.
            const SIZE: usize = 64 << 10;
            const REFILL_AT: usize = (16 << 20) / SIZE;
            let prefix: [_; REFILL_AT - 2] =
                std::array::from_fn(|_| unsafe { world.domain.alloc(heap, SIZE, 8) });
            world.alloc_layout(heap, SIZE, 8, false);
            world.alloc_layout(heap, SIZE, 8, true);
            if fault == Fault::Never {
                assert_eq!(world.domain.stats().cold_bytes, 31 * SIZE);
            }
            for block in prefix {
                if !block.is_null() {
                    unsafe { world.domain.free(heap, block) };
                }
            }
            world.domain.collect_domain(true);
            world.audit();
        }
    }
    for _ in 0..220 {
        world.step(120);
    }
    world
}

/// Runs the script with one fault. Returns whether the fault happened, and the refused requests.
fn fail_at(machine: Machine, seed: u64, fault: Fault) -> (bool, usize) {
    let mut world = script(machine, seed, fault);
    let happened = world.sim().faults.get() > 0;
    let refused = world.failed;
    world.audit();
    // The domain works again as soon as memory is there.
    world.sim().fault.set(Fault::Never);
    world.failed = 0;
    for _ in 0..40 {
        world.alloc();
    }
    assert_eq!(world.failed, 0);
    world.audit();
    world.finish();
    (happened, refused)
}

fn fail_everywhere(machine: Machine, seeds: &[u64]) {
    let seeds = if cfg!(miri) { &seeds[..1] } else { seeds };
    for seed in seeds {
        let calls = script(machine, *seed, Fault::Never).sim().calls.get();
        assert!(calls >= 15, "the script reaches only {calls} calls");
        let step = if cfg!(miri) { calls / 3 } else { 1 };
        let faults: Vec<Fault> = (0..calls)
            .step_by(step)
            .flat_map(|call| [Fault::Once(call), Fault::From(call)])
            .collect();
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
        let results: Vec<(bool, usize)> = std::thread::scope(|scope| {
            let chunks = faults.chunks(faults.len().div_ceil(workers));
            let threads: Vec<_> = chunks
                .map(|chunk| {
                    let run = |fault: &Fault| fail_at(machine, *seed, *fault);
                    scope.spawn(move || chunk.iter().map(run).collect::<Vec<_>>())
                })
                .collect();
            threads
                .into_iter()
                .flat_map(|thread| thread.join().unwrap())
                .collect()
        });
        // The number of map nodes depends on the addresses, so the last calls can be missing.
        let happened = results.iter().filter(|(happened, _)| *happened).count();
        assert!(
            happened * 10 >= results.len() * 8,
            "{happened} of {} faults",
            results.len()
        );
        assert!(results.iter().any(|(_, refused)| *refused > 0));
    }
}

#[test]
fn a_fault_at_every_call_linux() {
    fail_everywhere(LINUX, &SEEDS[..4]);
}

#[test]
fn a_fault_at_every_call_macos() {
    fail_everywhere(MACOS, &SEEDS[..4]);
}

#[test]
fn a_fault_at_every_call_windows() {
    fail_everywhere(WINDOWS, &SEEDS[..1]);
}

#[test]
fn a_fault_at_every_call_strict() {
    fail_everywhere(STRICT, &SEEDS[..4]);
}

#[test]
fn pages_larger_than_a_grain_use_reservations() {
    let mut world = World::new(HUGE_PAGES, 1, 1);
    for _ in 0..30 {
        world.alloc();
    }
    assert_eq!(world.domain.stats().segments, 0);
    assert_eq!(world.domain.stats().large_blocks, world.live.len());
    world.audit();
    world.finish();
}
