//! Every path of the engine once, with few bytes touched, so that Miri can run it:
//!
//! ```sh
//! MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-disable-isolation" \
//!     cargo +nightly miri test -p forge-allocator-core --test paths
//! ```

mod common;

use common::*;
use forge_allocator_core::{Domain, ThreadHeap};
use std::rc::Rc;

fn every_path(machine: Machine) {
    let domain = Rc::new(Domain::new(Sim::new(machine)));
    let os = domain.os();
    let (first, second) = (domain.create_heap(), domain.create_heap());
    let detached = ThreadHeap::detached();
    unsafe {
        // Batches, the local list, and a page that is used up: 8 blocks of 32 KiB in each.
        let medium: Vec<_> = (0..9).map(|_| domain.alloc(first, 32768, 8)).collect();
        let small: Vec<_> = (0..4).map(|_| domain.alloc(first, 48, 16)).collect();
        for (index, block) in medium.iter().chain(&small).enumerate() {
            block.cast::<usize>().write(index);
        }
        domain.free_sized(first, small[0], 48, 16);
        let reused_small = domain.alloc(first, 41, 16);
        #[cfg(not(feature = "hardened"))]
        assert_eq!(reused_small, small[0]);
        #[cfg(feature = "hardened")]
        assert_ne!(reused_small, small[0]);

        // Frees by another thread, with and without a size, and by one without state.
        domain.free_sized(second, reused_small, 48, 16);
        domain.free(second, small[1]);
        domain.free(detached, small[2]);
        for (index, block) in medium.into_iter().enumerate() {
            assert_eq!(block.cast::<usize>().read(), index);
            domain.free(if index % 2 == 0 { first } else { second }, block);
        }
        domain.collect_thread(first, false);

        // A resize in place, a move to another class, and one to a block of its own and back.
        let mut block = small[3];
        assert_eq!(block.cast::<usize>().read(), 9 + 3);
        assert!(domain.resize_in_place(block, 40));
        for (old, new) in [
            (40, 47),
            (47, 500),
            (500, 40_000),
            (40_000, 90_000),
            (90_000, 24),
        ] {
            block = domain.realloc(second, block, old, 8, new);
            assert_eq!(block.cast::<usize>().read(), 9 + 3);
        }
        domain.free_sized(first, block, 24, 8);

        // A freed large block again, and one that grows without a copy where the system can.
        let large = domain.alloc(first, 70_000, 8);
        domain.free_sized(second, large, 70_000, 8);
        let mut large = domain.alloc_zeroed(second, 70_000, 4096);
        assert_eq!(large.add(69_999).read(), 0);
        let moved = domain.remap(large, 4096, 200_000);
        if !moved.is_null() {
            large = moved;
        }
        domain.free(first, large);

        // A thread without state, and zeroed memory that was in use before.
        let lent = domain.alloc(detached, 100, 8);
        lent.write_bytes(0xFF, 100);
        domain.free_sized(detached, lent, 100, 8);
        let zeroed = domain.alloc_zeroed(first, 100, 8);
        assert!((0..100).all(|index| zeroed.add(index).read() == 0));
        domain.free_sized(first, zeroed, 100, 8);

        // Specialized class zeroed alloc and class realloc (including after in-place shrink).
        let k64 = forge_allocator_core::size_class(64, 8).unwrap();
        let k96 = forge_allocator_core::size_class(96, 8).unwrap();
        let k112 = forge_allocator_core::size_class(112, 8).unwrap();
        let zc = domain.alloc_zeroed_class(first, k64, 48);
        assert!((0..48).all(|index| zc.add(index).read() == 0));
        zc.write_bytes(0xAA, 48);
        let grown = domain.realloc_class(first, zc, k64, k96, 48);
        assert!((0..48).all(|index| grown.add(index).read() == 0xAA));
        domain.free_class(first, grown, k96);

        let shrunk = domain.alloc(first, 128, 8);
        shrunk.write_bytes(0x55, 96);
        assert_eq!(domain.realloc(first, shrunk, 128, 8, 96), shrunk);
        let regrown = domain.realloc_class(first, shrunk, k96, k112, 96);
        assert!((0..96).all(|index| regrown.add(index).read() == 0x55));
        domain.free_class(first, regrown, k112);

        // One refused request, then no memory at all.
        os.fault.set(Fault::Once(os.calls.get()));
        let saved = domain.alloc(first, 60_000, 8);
        assert!(!saved.is_null());
        os.fault.set(Fault::From(os.calls.get()));
        assert!(domain.alloc(first, 5 << 20, 8).is_null());
        os.fault.set(Fault::Never);
        domain.free_sized(first, saved, 60_000, 8);

        // Memory goes back in time, and the rest at the end.
        os.advance(1000);
        domain.collect_domain(false);
        assert_eq!(
            domain.audit().expect("a page breaks its equation").live(),
            0
        );
        domain.release_heap(first);
        domain.release_heap(second);
        domain.collect_domain(true);
    }
    let stats = domain.stats();
    assert_eq!((stats.segments, stats.large_blocks), (0, 0));
    assert_eq!(os.mapped(), stats.metadata_bytes);
}

#[test]
fn every_path_linux() {
    every_path(LINUX);
}

#[test]
fn every_path_macos() {
    every_path(MACOS);
}

#[test]
fn every_path_windows() {
    every_path(WINDOWS);
}

#[test]
fn every_path_strict() {
    every_path(STRICT);
}

#[cfg(not(feature = "hardened"))]
#[test]
fn grouped_pieces_survive_independent_reuse_trim_and_remap() {
    const SIZE: usize = 1 << 20;
    let domain = Rc::new(Domain::new(Sim::new(Machine {
        group_limit: 1,
        ..LINUX
    })));
    let heap = domain.create_heap();
    let os = domain.os();
    unsafe {
        let first = domain.alloc(heap, SIZE, 8);
        let left = domain.alloc(heap, SIZE, 8);
        assert_eq!(domain.stats().cold_bytes, SIZE);
        let right = domain.alloc_zeroed(heap, SIZE, 8);
        assert!(!first.is_null() && !left.is_null() && !right.is_null());
        assert_eq!(right, left.add(SIZE));
        assert_eq!(right.read(), 0);
        right.write(0x5a);

        // A best-fit request must clear even the first ordinary use of a piece.
        left.write_bytes(0xa5, SIZE);
        domain.free(heap, left);
        let shorter = SIZE * 7 / 8;
        let reused = domain.alloc_zeroed(heap, shorter, 8);
        assert_eq!(reused, left);
        assert_eq!(reused.read(), 0);
        assert_eq!(reused.add(shorter - 1).read(), 0);
        assert!(domain.resize_in_place(reused, SIZE / 2));
        domain.free(heap, reused);
        domain.collect_domain(true);
        assert_eq!(os.mapped() - domain.stats().metadata_bytes, 2 * SIZE);
        assert_eq!(right.read(), 0x5a);

        // Growing past the end must move without losing the live prefix.
        let moved = domain.remap(right, 8, 2 * SIZE);
        assert!(!moved.is_null());
        assert_ne!(moved, right);
        assert_eq!(moved.read(), 0x5a);
        // The moved block no longer occupies the original mapping.
        let next = domain.alloc(heap, SIZE, 8);
        let grouped = domain.alloc(heap, SIZE, 8);
        assert!(!next.is_null() && !grouped.is_null());
        assert_eq!(domain.stats().cold_bytes, SIZE);
        domain.free(heap, next);
        domain.free(heap, grouped);
        domain.free(heap, moved);
        domain.free(heap, first);
        domain.release_heap(heap);
    }
    domain.collect_domain(true);
    assert_eq!(os.mapped(), domain.stats().metadata_bytes);
}

#[cfg(not(feature = "hardened"))]
#[test]
fn group_limit_falls_back_until_the_last_piece_leaves() {
    const SIZE: usize = 1 << 20;
    let domain = Rc::new(Domain::new(Sim::new(Machine {
        group_limit: 1,
        ..LINUX
    })));
    let heap = domain.create_heap();
    let os = domain.os();
    unsafe {
        // Prime the repeated-size path, then refuse the first group. Its
        // claim must be available on the very next allocation.
        let first = domain.alloc(heap, SIZE, 8);
        os.fault.set(Fault::Once(os.calls.get()));
        let fallback = domain.alloc(heap, SIZE, 8);
        assert!(!first.is_null() && !fallback.is_null());
        assert_eq!(os.faults.get(), 1);
        assert_eq!(domain.stats().cold_bytes, 0);

        for _ in 0..if cfg!(miri) { 2 } else { 128 } {
            // With a limit of one, every successful refill also proves
            // that the previous group count returned to zero.
            let left = domain.alloc(heap, SIZE, 8);
            assert_eq!(domain.stats().cold_bytes, SIZE);
            let right = domain.alloc(heap, SIZE, 8);
            assert!(!left.is_null() && !right.is_null());
            assert_eq!(right, left.add(SIZE));
            domain.free(heap, left);
            domain.collect_domain(true);

            // One piece still holds the whole group's claim. Refusing a
            // batch must neither consume nor return a separated group slot.
            let faults = os.faults.get();
            os.fault.set(Fault::Once(os.calls.get()));
            let single = domain.alloc_zeroed(heap, SIZE, 8);
            assert_eq!(os.faults.get(), faults + 1);
            assert!(!single.is_null());
            assert_eq!(single.read(), 0);
            assert_eq!(domain.stats().cold_bytes, 0);
            domain.free(heap, single);
            domain.collect_domain(true);

            // At this peak the batch fills the 4 MiB minimum spare budget.
            let batch = domain.alloc_zeroed(heap, SIZE, 8);
            assert!(!batch.is_null());
            assert_eq!(batch.read(), 0);
            assert_eq!(domain.stats().cold_bytes, 3 * SIZE);
            let neighbor = domain.alloc(heap, SIZE, 8);
            assert_eq!(neighbor, batch.add(SIZE));
            neighbor.write(42);
            domain.free(heap, batch);
            domain.free(heap, right);
            domain.collect_domain(true);
            assert_eq!(os.mapped() - domain.stats().metadata_bytes, 3 * SIZE);

            // A live batch piece does not hold a slot. Moving it must
            // not return the new separated group's slot either.
            let grouped = domain.alloc(heap, SIZE, 8);
            assert_eq!(domain.stats().cold_bytes, SIZE);
            domain.collect_domain(true);
            let moved = domain.remap(neighbor, 8, 2 * SIZE);
            assert!(!moved.is_null() && moved != neighbor);
            assert_eq!(moved.read(), 42);
            let again = domain.alloc(heap, SIZE, 8);
            assert_eq!(domain.stats().cold_bytes, 3 * SIZE);
            domain.free(heap, grouped);
            domain.free(heap, moved);
            domain.free(heap, again);
            domain.collect_domain(true);
            assert_eq!(os.mapped() - domain.stats().metadata_bytes, 2 * SIZE);
        }
        domain.free(heap, fallback);
        domain.free(heap, first);
        domain.release_heap(heap);
    }
    domain.collect_domain(true);
    assert_eq!(os.mapped(), domain.stats().metadata_bytes);
}

#[cfg(not(feature = "hardened"))]
#[test]
fn a_remote_batch_stays_charged_until_reuse_or_collection() {
    const SIZE: usize = 64 << 10;
    let domain = Rc::new(Domain::new(Sim::new(Machine {
        group_limit: 0,
        ..LINUX
    })));
    let owner = domain.create_heap();
    let other = domain.create_heap();
    unsafe {
        let blocks: [_; 8] = std::array::from_fn(|_| domain.alloc(owner, SIZE, 8));
        for p in blocks {
            assert!(!p.is_null());
            p.write(123);
            domain.free(other, p);
        }
        let calls = domain.os().calls.get();
        assert_eq!(domain.stats().cold_bytes, 8 * SIZE);
        for i in 0..2 {
            let p = domain.alloc_zeroed(owner, SIZE, 8);
            assert!(blocks.contains(&p));
            assert_eq!(p.read(), 0);
            let stats = domain.stats();
            assert_eq!((stats.large_blocks, stats.used_bytes), (1, SIZE));
            assert_eq!(stats.cold_bytes, 7 * SIZE);
            assert_eq!(domain.os().calls.get(), calls);
            p.write(i + 1);
            domain.free(owner, p);
        }
        domain.collect_domain(true);
        assert_eq!(domain.stats().cold_bytes, 0);
        assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
        domain.release_heap(other);
        domain.release_heap(owner);
    }
}

#[cfg(not(feature = "hardened"))]
#[test]
fn a_batch_can_outlive_its_issuing_heap() {
    const SIZE: usize = 64 << 10;
    let domain = Rc::new(Domain::new(Sim::new(Machine {
        group_limit: 0,
        ..LINUX
    })));
    let owner = domain.create_heap();
    let other = domain.create_heap();
    unsafe {
        let blocks: [_; 8] = std::array::from_fn(|_| domain.alloc(owner, SIZE, 8));
        domain.release_heap(owner);
        for p in blocks {
            assert!(!p.is_null());
            domain.free(other, p);
        }
        let calls = domain.os().calls.get();
        let reused: [_; 8] = std::array::from_fn(|_| domain.alloc(other, SIZE, 8));
        assert_eq!(domain.os().calls.get(), calls);
        assert_eq!(domain.stats().cold_bytes, 0);
        for p in reused {
            assert!(blocks.contains(&p));
            domain.free(other, p);
        }
        domain.release_heap(other);
    }
    domain.collect_domain(true);
    assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
}

#[cfg(not(feature = "hardened"))]
#[test]
fn sized_frees_rotate_full_pages_within_the_same_clock() {
    let domain = Rc::new(Domain::new(Sim::new(LINUX)));
    let heap = domain.create_heap();
    unsafe {
        let first = domain.alloc(heap, 4096, 8);
        domain.free_sized(heap, first, 4096, 8);
        let blocks: [_; 48] = std::array::from_fn(|_| domain.alloc(heap, 4096, 8));
        assert_eq!(domain.audit().unwrap().active_pages, 3);
        for i in [0, 16, 32] {
            domain.free_sized(heap, blocks[i], 4096, 8);
            assert_eq!(domain.alloc(heap, 4096, 8), blocks[i]);
        }
        for p in blocks {
            domain.free(heap, p);
        }
        domain.collect_thread(heap, true);
        assert_eq!(domain.audit().unwrap().active_pages, 0);
        domain.release_heap(heap);
    }
}
