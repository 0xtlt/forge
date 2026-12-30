//! What a thread and a domain keep, and when memory goes back.

mod common;

use common::*;
use forge_allocator_core::classes::FIRST_MEDIUM_CLASS;
use forge_allocator_core::heap::{MAX_ACTIVE, MAX_ACTIVE_BYTES, MAX_ACTIVE_MEDIUM};
use forge_allocator_core::{
    CANARY_BYTES, CLASS_COUNT, Domain, EntropyQuality, SMALL_MAX, class_page_bytes, class_stride,
    size_class, usable_stride,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

/// Miri runs a thousand times slower.
const ROUNDS: usize = if cfg!(miri) { 2 } else { 40 };

/// Not a `Box`: a domain must not be borrowed as unique while it is in use.
fn domain(machine: Machine) -> Rc<Domain<Sim>> {
    Rc::new(Domain::new(Sim::new(machine)))
}

#[test]
fn a_new_domain_asks_for_nothing_and_the_first_block_for_one_segment() {
    let domain = domain(LINUX);
    assert_eq!(domain.os().calls.get(), 0);
    assert_eq!(domain.entropy_quality(), None);
    let heap = domain.create_heap();
    assert_eq!(
        domain.os().calls.get(),
        0,
        "a heap fits into the static area"
    );
    assert_eq!(domain.entropy_quality(), Some(EntropyQuality::Os));
    unsafe {
        let block = domain.alloc(heap, 100, 8);
        // One reservation plus two bilateral guard calls (leading + trailing in grain 0).
        assert_eq!(domain.os().calls.get(), 3);
        assert_eq!(domain.os().guards.get(), 2);
        domain.free_sized(heap, block, 100, 8);
        domain.release_heap(heap);
    }
}

#[test]
fn a_thread_keeps_few_pages() {
    let domain = domain(MACOS);
    let heap = domain.create_heap();
    let mut blocks = Vec::new();
    for round in 0..ROUNDS {
        for class in 0..CLASS_COUNT {
            let class = (class * 7 + round) % CLASS_COUNT;
            let block = unsafe { domain.alloc_class(heap, class) };
            assert!(!block.is_null());
            blocks.push((block, class));
            if cfg!(miri) && class % 8 != 0 {
                continue;
            }
            let totals = unsafe { domain.audit() }.unwrap();
            assert!(totals.active_pages <= MAX_ACTIVE, "{totals:?}");
            assert!(totals.active_medium <= MAX_ACTIVE_MEDIUM, "{totals:?}");
            assert!(totals.active_bytes <= MAX_ACTIVE_BYTES, "{totals:?}");
        }
    }
    // Giving a page up does not waste it: the next thread continues in it.
    let totals = unsafe { domain.audit() }.unwrap();
    let needed = |class| ROUNDS.div_ceil(class_page_bytes(class) / class_stride(class));
    assert_eq!(totals.pages, (0..CLASS_COUNT).map(needed).sum::<usize>());
    unsafe {
        for (block, class) in blocks {
            domain.free_class(heap, block, class);
        }
        domain.release_heap(heap);
    }
}

#[test]
fn one_medium_class_can_not_pass_the_byte_limit() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    let mut blocks = Vec::new();
    for step in 0..ROUNDS {
        for class in [79, 78, 20, 21, 22, 23] {
            blocks.push(unsafe { domain.alloc_class(heap, class) });
        }
        let totals = unsafe { domain.audit() }.unwrap();
        assert!(
            totals.active_bytes <= MAX_ACTIVE_BYTES,
            "step {step}: {totals:?}"
        );
    }
    unsafe {
        blocks
            .into_iter()
            .for_each(|block| domain.free(heap, block));
        domain.release_heap(heap);
    }
}

/// Fills `pages` pages with blocks of stride 1 KiB (64 per page) and frees all of them.
fn wave(domain: &Domain<Sim>, pages: usize) {
    let req = usable_stride(1024);
    let heap = domain.create_heap();
    unsafe {
        let blocks: Vec<_> = (0..pages * 64)
            .map(|_| domain.alloc(heap, req, 8))
            .collect();
        assert!(domain.stats().used_bytes >= pages << 16);
        for block in blocks {
            domain.free_sized(heap, block, req, 8);
        }
        domain.release_heap(heap);
    }
}

#[test]
fn empty_pages_wait_before_their_memory_goes_back() {
    for machine in [LINUX, MACOS, WINDOWS] {
        let domain = domain(machine);
        let os = domain.os();
        wave(&domain, 6);
        domain.collect_domain(false);
        assert_eq!(domain.stats().cold_bytes, 6 << 16);
        assert_eq!(os.purges.get(), 0);

        // New use of the same pages needs no call at all.
        let calls = os.calls.get();
        wave(&domain, 6);
        assert_eq!((os.calls.get(), os.purges.get()), (calls, 0));

        os.advance(31);
        domain.collect_domain(false);
        assert_eq!(domain.stats().cold_bytes, 6 << 16);
        os.advance(1);
        domain.collect_domain(false);
        assert_eq!(domain.stats().cold_bytes, 0);
        // The last page leaves its segment empty, and one empty segment stays.
        assert_eq!(os.purges.get(), 6);
        assert_eq!(domain.stats().segments, 1);

        domain.collect_domain(true);
        assert_eq!(domain.stats().segments, 0);
        assert_eq!(os.mapped(), domain.stats().metadata_bytes);
    }
}

#[test]
fn many_empty_pages_go_back_at_once() {
    let domain = domain(LINUX);
    wave(&domain, 200);
    domain.collect_domain(false);
    assert!(
        domain.stats().cold_bytes <= 512 << 10,
        "{:?}",
        domain.stats()
    );
    // Eight pages can be in two segments, and one empty segment stays.
    assert!(domain.stats().segments <= 3, "{:?}", domain.stats());
}

#[test]
fn large_blocks_wait_under_their_four_mib_floor() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    let os = domain.os();
    unsafe {
        let first = domain.alloc(heap, 100_000, 8);
        first.write_bytes(0xA5, 100_000);
        domain.free_sized(heap, first, 100_000, 8);
        let calls = os.calls.get();
        // The same memory again, and zeroed if the program wants that.
        let second = domain.alloc_zeroed(heap, 90_000, 8);
        assert_eq!((second, os.calls.get()), (first, calls));
        assert!((0..90_000).all(|i| second.add(i).read() == 0));
        domain.free_sized(heap, second, 90_000, 8);

        // A 1 MiB block fits under the 4 MiB spare floor and is reused without new OS calls.
        let one_mib = domain.alloc(heap, 1 << 20, 8);
        domain.free_sized(heap, one_mib, 1 << 20, 8);
        let calls = os.calls.get();
        let reused = domain.alloc(heap, 1 << 20, 8);
        assert_eq!((reused, os.calls.get()), (one_mib, calls));
        domain.free_sized(heap, reused, 1 << 20, 8);

        // A block that does not fit under the 4 MiB spare floor goes back at once.
        let non_meta_before = os.mapped() - domain.stats().metadata_bytes;
        let big = domain.alloc(heap, 5 << 20, 8);
        domain.free_sized(heap, big, 5 << 20, 8);
        assert_eq!(os.mapped() - domain.stats().metadata_bytes, non_meta_before);
        os.advance(32);
        domain.collect_domain(false);
        assert_eq!(domain.stats().cold_bytes, 0);
        assert_eq!(os.mapped(), domain.stats().metadata_bytes);
        domain.release_heap(heap);
    }
}

#[cfg(not(feature = "hardened"))]
#[test]
fn repeated_extents_share_a_bounded_expiring_budget() {
    for size in [64 << 10, 1 << 20] {
        let domain = domain(LINUX);
        let heap = domain.create_heap();
        let os = domain.os();
        let wave = |bytes| unsafe {
            let blocks: Vec<_> = (0..bytes / size)
                .map(|_| domain.alloc(heap, size, 8))
                .collect();
            for p in blocks {
                assert!(!p.is_null());
                domain.free(heap, p);
            }
        };
        wave(16 << 20);
        let calls = os.calls.get();
        wave(16 << 20);
        assert_eq!(os.calls.get(), calls);
        wave(20 << 20);
        assert_eq!(domain.stats().cold_bytes, 16 << 20);
        os.advance(32);
        domain.collect_domain(false);
        assert_eq!(os.mapped(), domain.stats().metadata_bytes);
        wave(8 << 20);
        unsafe { domain.release_heap(heap) };
        domain.collect_domain(true);
        assert_eq!(os.mapped(), domain.stats().metadata_bytes);
    }
}

#[cfg(not(feature = "hardened"))]
#[test]
fn giving_up_a_partly_reissued_run_preserves_both_neighbors() {
    let domain = domain(LINUX);
    let owner = domain.create_heap();
    let other = domain.create_heap();
    unsafe {
        // Fill a page, then return an interior run crossing two bitmap words.
        let mut blocks: Vec<_> = (0..256)
            .map(|i| {
                let p = domain.alloc(owner, 256, 8);
                assert!(!p.is_null());
                p.write_bytes(i as u8, 256);
                p
            })
            .collect();
        for p in blocks.drain(45..147) {
            domain.free(other, p);
        }
        assert_eq!(domain.audit().unwrap().returning, 102);
        let first = domain.alloc_zeroed(owner, 256, 8);
        assert!(!first.is_null());
        assert_eq!(std::slice::from_raw_parts(first, 256), &[0; 256]);
        assert!(domain.audit().unwrap().unserved > 0);
        domain.collect_thread(owner, true);
        let mut recycled = vec![first];
        for _ in 1..102 {
            let p = domain.alloc_zeroed(other, 256, 8);
            assert!(!p.is_null());
            assert!(!recycled.contains(&p));
            assert_eq!(std::slice::from_raw_parts(p, 256), &[0; 256]);
            recycled.push(p);
        }
        let totals = domain.audit().unwrap();
        assert_eq!((totals.pages, totals.live()), (1, 256));
        for (i, p) in (0..45).chain(147..256).zip(blocks) {
            assert_eq!(std::slice::from_raw_parts(p, 256), &[i as u8; 256]);
            domain.free(owner, p);
        }
        for p in recycled {
            domain.free(other, p);
        }
        domain.release_heap(owner);
        domain.release_heap(other);
        domain.collect_domain(true);
        assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
    }
}

#[test]
fn resize_follows_the_capacity_of_the_block() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    let cap_1k = usable_stride(1024);
    let half_plus_one = cap_1k / 2 + 1;
    let half = cap_1k / 2;
    let expected_small = usable_stride(class_stride(size_class(half, 8).unwrap()));
    unsafe {
        let block = domain.alloc(heap, 1000, 8);
        assert_eq!(domain.usable_size(block), cap_1k);
        assert!(domain.resize_in_place(block, cap_1k));
        assert!(!domain.resize_in_place(block, cap_1k + 1));
        assert!(!domain.resize_in_place(block, 0));
        assert!(domain.remap(block, 8, cap_1k + 1).is_null());
        // Above half of the capacity, a smaller size changes nothing.
        assert_eq!(domain.realloc(heap, block, cap_1k, 8, half_plus_one), block);
        // The block still holds `cap_1k` bytes, whatever its layout says.
        assert_eq!(domain.realloc(heap, block, half_plus_one, 8, cap_1k), block);
        let small = domain.realloc(heap, block, cap_1k, 8, half);
        assert_ne!(small, block);
        assert_eq!(domain.usable_size(small), expected_small);
        // A size of another class finds its page all the same.
        assert!(domain.resize_in_place(small, 8));
        domain.free_sized(heap, small, 8, 8);

        let large = domain.alloc(heap, 100_000, 8);
        assert!(domain.resize_in_place(large, 200));
        assert_eq!(domain.usable_size(large), 4096);
        domain.free_sized(heap, large, 200, 8);
        assert_eq!(domain.stats().large_blocks, 0);
        assert_eq!(domain.audit().unwrap().live(), 0);
        domain.release_heap(heap);
    }
}

#[test]
fn keys_hide_the_links_of_free_blocks() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    unsafe {
        let anchor = domain.alloc(heap, 64, 8);
        let blocks: Vec<_> = (0..4).map(|_| domain.alloc(heap, 64, 8)).collect();
        for block in &blocks {
            domain.free_sized(heap, *block, 64, 8);
        }
        // In hardened mode, drain quarantine into the page's local free list while `anchor`
        // keeps the page active.
        #[cfg(feature = "hardened")]
        domain.collect_thread(heap, false);
        for block in &blocks {
            let word = block.cast::<usize>().read();
            assert!(blocks.iter().all(|other| other.addr() != word) && word != 0);
        }
        domain.free_sized(heap, anchor, 64, 8);
        domain.release_heap(heap);
    }
}

#[test]
fn a_refused_request_is_tried_once_more() {
    for machine in [LINUX, WINDOWS] {
        let domain = domain(machine);
        let heap = domain.create_heap();
        let os = domain.os();
        unsafe {
            for (index, size) in [100, 100_000].into_iter().enumerate() {
                os.fault.set(Fault::Once(os.calls.get()));
                let block = domain.alloc(heap, size, 8);
                assert!(!block.is_null(), "{machine:?}: {size} bytes");
                assert_eq!(os.faults.get(), index + 1);

                // Without memory, a block that must grow stays as it is.
                block.write_bytes(0x5A, size);
                os.fault.set(Fault::From(os.calls.get()));
                assert!(domain.realloc(heap, block, size, 8, 8 << 20).is_null());
                assert!((0..size).all(|i| block.add(i).read() == 0x5A));
                os.fault.set(Fault::Never);
                os.faults.set(index + 1);
                domain.free_sized(heap, block, size, 8);
            }
            domain.release_heap(heap);
        }
    }
}

#[test]
fn the_map_forgets_returned_memory() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    unsafe {
        // The second block keeps the segment.
        let (old, other) = (domain.alloc(heap, 64, 8), domain.alloc(heap, 128, 8));
        let large = domain.alloc(heap, 100_000, 8);
        domain.free_sized(heap, old, 64, 8);
        domain.free_sized(heap, large, 100_000, 8);
        domain.collect_thread(heap, true);
        domain.collect_domain(true);
        assert_eq!(domain.stats().segments, 1);
        assert_eq!(
            domain.usable_size(other),
            usable_stride(class_stride(size_class(128, 8).unwrap()))
        );
        for gone in [old, large] {
            let lookup = AssertUnwindSafe(|| domain.usable_size(gone));
            assert!(catch_unwind(lookup).is_err());
        }
        domain.free_sized(heap, other, 128, 8);
        domain.release_heap(heap);
    }
}

#[test]
fn windows_weak_purge_then_partial_strong_purge_keeps_alloc_zeroed_clean() {
    let domain = domain(WINDOWS);
    let heap = domain.create_heap();
    let os = domain.os();
    unsafe {
        // Keep the segment alive across the strong collection.
        let anchor = domain.alloc(heap, 64, 8);

        // 1. Commit all 4 grains (256 KiB) of a medium 32 KiB page and write non-zero bytes.
        let med_req = SMALL_MAX - CANARY_BYTES;
        let blocks: Vec<_> = (0..8)
            .map(|_| {
                let p = domain.alloc(heap, med_req, 8);
                p.write_bytes(0xAA, med_req);
                p
            })
            .collect();

        // 2. Free all 8 blocks and return the page to cold.
        for p in blocks {
            domain.free_sized(heap, p, med_req, 8);
        }
        domain.collect_thread(heap, false);

        // 3. Weak purge (MEM_RESET): returns Purged::Unknown, leaving all 4 grains committed.
        os.advance(32);
        domain.collect_domain(false);
        assert_eq!(domain.stats().cold_bytes, 0);

        // 4. Reuse those 4 grains for only 1 block (committing only the first 64 KiB).
        let one = domain.alloc(heap, med_req, 8);
        one.write_bytes(0xBB, med_req);

        // 5. Free that single block and trigger a strong purge on the page.
        domain.free_sized(heap, one, med_req, 8);
        domain.collect_thread(heap, false);
        domain.collect_domain(true);

        // 6. Allocate all 8 blocks via alloc_zeroed and verify every byte is zero.
        let zeroed: Vec<_> = (0..8)
            .map(|i| {
                let p = domain.alloc_zeroed(heap, med_req, 8);
                let bytes = std::slice::from_raw_parts(p, med_req);
                assert!(
                    bytes.iter().all(|b| *b == 0),
                    "block {i} from alloc_zeroed contained non-zero byte"
                );
                p
            })
            .collect();

        for p in zeroed {
            domain.free_sized(heap, p, med_req, 8);
        }
        domain.free_sized(heap, anchor, 64, 8);
        domain.release_heap(heap);
        domain.collect_domain(true);
    }
}

#[test]
fn remotely_freed_pages_do_not_strand_in_depot() {
    // 1. Thread exit drains all remote frees (> DRAIN_BUDGET = 64) so empty pages reach cold at once.
    {
        let domain = domain(LINUX);
        let owner = domain.create_heap();
        let other = domain.create_heap();
        unsafe {
            let blocks: Vec<_> = (0..200).map(|_| domain.alloc(owner, 8, 8)).collect();
            for p in blocks {
                domain.free_sized(other, p, 8, 8);
            }
            domain.release_heap(owner);
            assert_eq!(domain.stats().used_bytes, 0);
            assert_eq!(domain.stats().cold_bytes, 64 << 10);
            domain.release_heap(other);
            domain.collect_domain(true);
        }
    }

    // 2. Evicting a page via `surrender` leaves unclaimed returns. Depot
    // maintenance (`step`) must still pick it up via `pop_refilled` and move it to cold.
    {
        let single_shard = Machine {
            processors: 1,
            ..LINUX
        };
        let domain = domain(single_shard);
        let owner1 = domain.create_heap();
        let owner2 = domain.create_heap();
        let other = domain.create_heap();
        unsafe {
            // Class 24 has 288-byte blocks (227 per 64 KiB page).
            let page_a: Vec<_> = (0..200).map(|_| domain.alloc_class(owner1, 24)).collect();
            let page_b: Vec<_> = (0..100).map(|_| domain.alloc_class(owner2, 24)).collect();

            // Remote-free every block of `page_a` while `owner1` still owns it.
            for p in page_a {
                domain.free_class(other, p, 24);
            }
            // Eviction leaves all 200 returns in the bitmap because a single
            // bounded drain cannot reclaim the page.
            let mut keepers = Vec::new();
            // Fill the other slots without reusing the victim's class.
            for class in (0..=MAX_ACTIVE).filter(|&class| class != 24) {
                keepers.push((domain.alloc_class(owner1, class), class));
            }
            assert_eq!(domain.stats().cold_bytes, 0);
            #[cfg(not(feature = "hardened"))]
            assert_eq!(domain.audit().unwrap().returning, 200);

            // Remote-free `page_b` (still owned by `owner2`) to trigger `step(0, 24)` without
            // allocating from the depot. `pop_refilled` must notice the remaining returns.
            for p in page_b {
                domain.free_class(other, p, 24);
            }
            // In hardened mode, the 1 MiB FIFO quarantine retains these 300 blocks until
            // collection drains the quarantine.
            #[cfg(feature = "hardened")]
            domain.collect_domain(false);
            assert_eq!(
                domain.stats().cold_bytes,
                64 << 10,
                "stranded page with pending remote frees was not reclaimed: {:?}",
                domain.stats()
            );

            for (p, class) in keepers {
                domain.free_class(owner1, p, class);
            }
            domain.release_heap(owner1);
            domain.release_heap(owner2);
            domain.release_heap(other);
            domain.collect_domain(true);
        }
    }
}

#[test]
fn impossible_sizes_do_not_trigger_relieve() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    let os = domain.os();
    unsafe {
        // Put one empty page in cold so a spurious `relieve` would purge it.
        let p = domain.alloc(heap, 64, 8);
        domain.free_sized(heap, p, 64, 8);
        domain.collect_thread(heap, false);
        assert_eq!(domain.stats().cold_bytes, 64 << 10);
        let purges = os.purges.get();

        assert!(domain.alloc(heap, isize::MAX as usize, 8).is_null());
        assert!(domain.alloc(heap, usize::MAX, 8).is_null());
        assert!(domain.alloc(heap, 1 << 48, 8).is_null());
        assert!(domain.alloc(heap, 64, 1 << 47).is_null());

        assert_eq!(os.purges.get(), purges);
        assert_eq!(domain.stats().cold_bytes, 64 << 10);

        domain.release_heap(heap);
        domain.collect_domain(true);
    }
}

#[test]
fn pressure_clears_after_failed_huge_alloc_even_when_cold_is_empty() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    let os = domain.os();
    unsafe {
        // Trigger a real OS reservation failure on a large request so `relieve` sets
        // `pressure = true` while leaving `cold.bytes() == 0`.
        os.fault.set(Fault::From(os.calls.get()));
        assert!(domain.alloc(heap, 2 << 20, 8).is_null());
        os.fault.set(Fault::Never);
        assert_eq!(domain.stats().cold_bytes, 0);

        // While pressure is active, spare caching is disabled: a 1 MiB block returns immediately.
        let p = domain.alloc(heap, 1 << 20, 8);
        assert!(!p.is_null());
        domain.free_sized(heap, p, 1 << 20, 8);
        assert_eq!(domain.stats().cold_bytes, 0);

        // Advance past PEAK_WINDOW (1000 ms) and run maintenance while cold is empty.
        os.advance(1_500);
        domain.collect_domain(false);

        // Pressure must now be cleared, restoring the 4 MiB spare cache for large blocks.
        let p = domain.alloc(heap, 1 << 20, 8);
        assert!(!p.is_null());
        // The standard profile also admits the other half of a fresh group.
        let pending = if cfg!(feature = "hardened") {
            0
        } else {
            1 << 20
        };
        assert_eq!(domain.stats().cold_bytes, pending);
        domain.free_sized(heap, p, 1 << 20, 8);
        assert_eq!(domain.stats().cold_bytes, pending + (1 << 20));

        domain.release_heap(heap);
        domain.collect_domain(true);
    }
}

#[test]
fn entropy_quality_tracks_os_and_weak_fallback() {
    {
        let sim = Sim::new(LINUX);
        sim.entropy_quality.set(EntropyQuality::Os);
        let domain = Rc::new(Domain::new(sim));
        assert_eq!(domain.entropy_quality(), None);
        assert_eq!(domain.stats().entropy_quality, None);
        let heap = domain.create_heap();
        assert_eq!(domain.entropy_quality(), Some(EntropyQuality::Os));
        assert_eq!(domain.stats().entropy_quality, Some(EntropyQuality::Os));
        unsafe { domain.release_heap(heap) };
    }
    {
        let sim = Sim::new(LINUX);
        sim.entropy_quality.set(EntropyQuality::WeakFallback);
        let domain = Rc::new(Domain::new(sim));
        assert_eq!(domain.entropy_quality(), None);
        assert_eq!(domain.stats().entropy_quality, None);
        #[cfg(not(feature = "hardened"))]
        {
            let heap = domain.create_heap();
            assert_eq!(domain.entropy_quality(), Some(EntropyQuality::WeakFallback));
            assert_eq!(
                domain.stats().entropy_quality,
                Some(EntropyQuality::WeakFallback)
            );
            unsafe { domain.release_heap(heap) };
        }
        #[cfg(feature = "hardened")]
        {
            let res = catch_unwind(AssertUnwindSafe(|| domain.create_heap()));
            assert!(
                res.is_err(),
                "hardened profile must refuse WeakFallback entropy via fatal()"
            );
        }
    }
}

#[test]
fn segment_directory_guard_pages_protect_grain_zero_bilaterally() {
    const SEGMENT_BYTES: usize = 4 << 20;
    const GRAIN_BYTES: usize = 64 << 10;
    const DIRECTORY_BYTES: usize = 32 << 10;
    const BILATERAL_GUARD_BYTES: usize = 16 << 10;

    // 4 KiB (Linux, Windows, Strict) and 16 KiB (macOS): bilateral 16 KiB + 32 KiB + 16 KiB layout.
    for machine in [LINUX, MACOS, WINDOWS, STRICT] {
        let domain = domain(machine);
        let heap = domain.create_heap();
        let os = domain.os();
        unsafe {
            let block = domain.alloc(heap, 64, 8);
            assert!(!block.is_null());
            assert_eq!(os.guards.get(), 2, "{machine:?}");

            let seg_base = block.addr() & !(SEGMENT_BYTES - 1);
            let leading_start = seg_base;
            let dir_start = seg_base + BILATERAL_GUARD_BYTES;
            let trailing_start = dir_start + DIRECTORY_BYTES;
            assert_eq!(
                trailing_start + BILATERAL_GUARD_BYTES,
                seg_base + GRAIN_BYTES
            );

            // Both leading [0, 16 KiB) and trailing [48 KiB, 64 KiB) bands are guarded, while the
            // directory [16 KiB, 48 KiB) itself is committed and usable.
            os.assert_guarded(leading_start, BILATERAL_GUARD_BYTES);
            os.assert_usable(
                core::ptr::without_provenance_mut(dir_start),
                DIRECTORY_BYTES,
            );
            os.assert_guarded(trailing_start, BILATERAL_GUARD_BYTES);

            // Reads/writes to either guard band (start and end) must be rejected by the simulator.
            for addr in [
                leading_start,
                leading_start + BILATERAL_GUARD_BYTES - 1,
                trailing_start,
                trailing_start + BILATERAL_GUARD_BYTES - 1,
            ] {
                let probe = AssertUnwindSafe(|| {
                    os.assert_usable(core::ptr::without_provenance_mut(addr), 1);
                });
                assert!(
                    catch_unwind(probe).is_err(),
                    "{machine:?}: expected guarded rejection at {addr:#x}"
                );
            }

            domain.free_sized(heap, block, 64, 8);
            domain.release_heap(heap);
            domain.collect_domain(true);
        }
    }

    // On 32 KiB pages: directory at [0, 32 KiB), trailing guard at [32 KiB, 64 KiB).
    {
        let domain = domain(LINUX_32K);
        let heap = domain.create_heap();
        let os = domain.os();
        unsafe {
            let block = domain.alloc(heap, 64, 8);
            assert!(!block.is_null());
            assert_eq!(os.guards.get(), 1);

            let seg_base = block.addr() & !(SEGMENT_BYTES - 1);
            os.assert_usable(core::ptr::without_provenance_mut(seg_base), DIRECTORY_BYTES);
            os.assert_guarded(seg_base + DIRECTORY_BYTES, GRAIN_BYTES - DIRECTORY_BYTES);
            let probe = AssertUnwindSafe(|| {
                os.assert_usable(
                    core::ptr::without_provenance_mut(seg_base + DIRECTORY_BYTES),
                    1,
                );
            });
            assert!(catch_unwind(probe).is_err());

            domain.free_sized(heap, block, 64, 8);
            domain.release_heap(heap);
            domain.collect_domain(true);
        }
    }

    // On 64 KiB pages the directory fills grain 0, so no guard is applied and no data grain is lost.
    {
        let domain = domain(LINUX_64K);
        let heap = domain.create_heap();
        unsafe {
            let block = domain.alloc(heap, 64, 8);
            assert!(!block.is_null());
            assert_eq!(domain.os().guards.get(), 0);
            domain.free_sized(heap, block, 64, 8);
            domain.release_heap(heap);
            domain.collect_domain(true);
        }
    }

    // Failing EITHER the first (leading, call 1) OR second (trailing, call 2) guard releases the
    // entire segment cleanly with zero leaked mapping.
    for (fault_call, expected_guards_before_release) in [(1usize, 0usize), (2usize, 1usize)] {
        for machine in [LINUX, MACOS] {
            let domain = domain(machine);
            let heap = domain.create_heap();
            let os = domain.os();
            // Call 0 is reserve; call 1 is leading guard; call 2 is trailing guard.
            os.fault.set(Fault::From(fault_call));
            unsafe {
                let block = domain.alloc(heap, 64, 8);
                assert!(block.is_null(), "{machine:?} fault={fault_call}");
                assert_eq!(domain.stats().segments, 0, "{machine:?} fault={fault_call}");
                assert_eq!(
                    os.mapped(),
                    domain.stats().metadata_bytes,
                    "{machine:?} fault={fault_call}: leaked mapping on guard failure"
                );
                assert_eq!(
                    os.guards.get(),
                    expected_guards_before_release,
                    "{machine:?} fault={fault_call}"
                );

                // Once faults clear, allocation recovers cleanly.
                os.fault.set(Fault::Never);
                let recovered = domain.alloc(heap, 64, 8);
                assert!(!recovered.is_null(), "{machine:?} fault={fault_call}");
                assert_eq!(
                    os.guards.get(),
                    expected_guards_before_release + 2,
                    "{machine:?} fault={fault_call}"
                );
                domain.free_sized(heap, recovered, 64, 8);
                domain.release_heap(heap);
                domain.collect_domain(true);
            }
        }
    }

    // Single transient failure on the second guard (call 2) triggers retry inside alloc_slow,
    // releases the first reservation cleanly, and succeeds on retry with zero leaked mapping.
    {
        let domain = domain(LINUX);
        let heap = domain.create_heap();
        let os = domain.os();
        os.fault.set(Fault::Once(2));
        unsafe {
            let block = domain.alloc(heap, 64, 8);
            assert!(!block.is_null());
            assert_eq!(domain.stats().segments, 1);
            assert_eq!(os.mapped(), SEGMENT_BYTES + domain.stats().metadata_bytes);
            assert_eq!(os.guards.get(), 3);
            domain.free_sized(heap, block, 64, 8);
            domain.release_heap(heap);
            domain.collect_domain(true);
            assert_eq!(os.mapped(), domain.stats().metadata_bytes);
        }
    }
}

#[test]
fn address_coupled_freelist_and_immediate_double_free_trap() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    unsafe {
        let a = domain.alloc(heap, 64, 8);
        let b = domain.alloc(heap, 64, 8);
        let c = domain.alloc(heap, 64, 8);

        // First free when head is null must succeed (no false positive).
        domain.free_sized(heap, a, 64, 8);
        #[cfg(not(feature = "hardened"))]
        let word_a = a.cast::<usize>().read();

        // Immediate double-free of `a` via free_sized, free_class, and free must trap.
        let k64 = size_class(64, 8).unwrap();
        assert!(catch_unwind(AssertUnwindSafe(|| domain.free_sized(heap, a, 64, 8))).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| domain.free_class(heap, a, k64))).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| domain.free(heap, a))).is_err());

        // In normal mode, pop `a` back so head is null again, then free `b`: both `a` and `b`
        // pointed to null, yet their stored words differ because encoding is coupled to
        // `slot_addr >> 3`. In hardened mode, `a` waits in quarantine until drained.
        #[cfg(not(feature = "hardened"))]
        {
            assert_eq!(domain.alloc(heap, 64, 8), a);
            domain.free_sized(heap, b, 64, 8);
            let word_b = b.cast::<usize>().read();
            assert_ne!(word_a, word_b);
            assert_eq!(word_a ^ word_b, (a.addr() >> 3) ^ (b.addr() >> 3));
            domain.free_sized(heap, a, 64, 8);
        }
        #[cfg(feature = "hardened")]
        {
            let next = domain.alloc(heap, 64, 8);
            assert_ne!(next, a, "hardened quarantine must delay immediate reuse");
            domain.free_sized(heap, next, 64, 8);
            domain.free_sized(heap, b, 64, 8);
        }

        // Freeing distinct blocks in order succeeds cleanly.
        domain.free_sized(heap, c, 64, 8);
        assert_eq!(domain.audit().unwrap().live(), 0);
        domain.release_heap(heap);
        domain.collect_domain(true);
    }
}

#[test]
fn alloc_zeroed_class_and_realloc_class_cover_all_edge_cases() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    let k32 = size_class(32, 8).unwrap();
    let k64 = size_class(64, 8).unwrap();
    let k96 = size_class(96, 8).unwrap();
    let k112 = size_class(112, 8).unwrap();
    unsafe {
        // Fresh page block via alloc_zeroed_class is zeroed without redundant work,
        // and recycled dirty block is re-zeroed.
        let z1 = domain.alloc_zeroed_class(heap, k64, 50);
        assert!(!z1.is_null());
        assert!((0..50).all(|i| z1.add(i).read() == 0));
        z1.write_bytes(0xEE, 64);
        domain.free_class(heap, z1, k64);

        let z2 = domain.alloc_zeroed_class(heap, k64, 50);
        #[cfg(not(feature = "hardened"))]
        assert_eq!(z2, z1);
        #[cfg(feature = "hardened")]
        assert_ne!(z2, z1);
        assert!((0..50).all(|i| z2.add(i).read() == 0));
        domain.free_class(heap, z2, k64);

        // Normal growth via realloc_class and same-class no-op.
        let p = domain.alloc_class(heap, k32);
        for i in 0..32u8 {
            p.add(i as usize).write(i.wrapping_add(1));
        }
        assert_eq!(domain.realloc_class(heap, p, k32, k32, 32), p);
        let p64 = domain.realloc_class(heap, p, k32, k64, 32);
        assert!(!p64.is_null() && p64 != p);
        for i in 0..32u8 {
            assert_eq!(p64.add(i as usize).read(), i.wrapping_add(1));
        }
        domain.free_class(heap, p64, k64);

        // In-place shrink (128 -> 96 stays in 128 B page), then grow via realloc_class(k96 -> k112).
        let p128 = domain.alloc(heap, 128, 8);
        for i in 0..96u8 {
            p128.add(i as usize).write(i ^ 0x5A);
        }
        let shrunk = domain.realloc(heap, p128, 128, 8, 96);
        assert_eq!(
            shrunk, p128,
            "128 -> 96 stays in place in 128 B physical class"
        );
        let grown = domain.realloc_class(heap, shrunk, k96, k112, 96);
        assert!(!grown.is_null() && grown != shrunk);
        for i in 0..96u8 {
            assert_eq!(grown.add(i as usize).read(), i ^ 0x5A);
        }

        // OOM during realloc_class (on a commit-on-demand OS where the new class requires commit)
        // leaves the old block untouched and live.
        {
            let oom_domain = Rc::new(Domain::new(Sim::new(WINDOWS)));
            let oom_heap = oom_domain.create_heap();
            let oom_os = oom_domain.os();
            let b = oom_domain.alloc_class(oom_heap, k112);
            assert!(!b.is_null());
            for i in 0..96u8 {
                b.add(i as usize).write(i ^ 0x5A);
            }
            oom_os.fault.set(Fault::From(oom_os.calls.get()));
            let k_new = size_class(4096, 8).unwrap();
            let oom = oom_domain.realloc_class(oom_heap, b, k112, k_new, 96);
            assert!(oom.is_null());
            for i in 0..96u8 {
                assert_eq!(b.add(i as usize).read(), i ^ 0x5A);
            }
            oom_os.fault.set(Fault::Never);
            oom_domain.free_class(oom_heap, b, k112);
            assert_eq!(oom_domain.audit().unwrap().live(), 0);
            oom_domain.release_heap(oom_heap);
            oom_domain.collect_domain(true);
        }
        domain.free_class(heap, grown, k112);

        // Large block shrunk in place to small logical size, then moved via realloc_class.
        let large = domain.alloc(heap, 100_000, 8);
        assert!(domain.resize_in_place(large, 32));
        for i in 0..32u8 {
            large.add(i as usize).write(i.wrapping_mul(3));
        }
        let moved = domain.realloc_class(heap, large, k32, k64, 32);
        assert!(!moved.is_null());
        for i in 0..32u8 {
            assert_eq!(moved.add(i as usize).read(), i.wrapping_mul(3));
        }
        domain.free_class(heap, moved, k64);
        assert_eq!(domain.stats().large_blocks, 0);
        assert_eq!(domain.audit().unwrap().live(), 0);

        domain.release_heap(heap);
        domain.collect_domain(true);
    }
}

#[test]
fn constant_shrinks_stay_in_place_and_never_fail_under_oom() {
    let domain = domain(WINDOWS);
    let heap = domain.create_heap();
    let os = domain.os();
    unsafe {
        // 128 -> 96 stays in place (zero copy, zero new allocation) even under total OOM.
        let p128 = domain.alloc(heap, 128, 8);
        assert!(!p128.is_null());
        for i in 0..96u8 {
            p128.add(i as usize).write(i ^ 0xA5);
        }
        let calls_before = os.calls.get();
        os.fault.set(Fault::From(calls_before));
        let shrunk_96 = domain.realloc(heap, p128, 128, 8, 96);
        assert_eq!(shrunk_96, p128, "128 -> 96 must stay in place under OOM");
        assert_eq!(
            os.calls.get(),
            calls_before,
            "in-place shrink must make zero OS calls"
        );
        for i in 0..96u8 {
            assert_eq!(shrunk_96.add(i as usize).read(), i ^ 0xA5);
        }

        // Larger shrink (96 -> 32, where 32 <= 128/2 so generic realloc tries to allocate a 32 B
        // class) must still return the old block (never null!) under OOM.
        let shrunk_32 = domain.realloc(heap, shrunk_96, 96, 8, 32);
        assert_eq!(
            shrunk_32, p128,
            "shrink below capacity/2 must return the old block instead of null on OOM"
        );
        for i in 0..32u8 {
            assert_eq!(shrunk_32.add(i as usize).read(), i ^ 0xA5);
        }

        // Even direct realloc_class with new_class < old_class returns the old block on OOM.
        let k128 = size_class(128, 8).unwrap();
        let k32 = size_class(32, 8).unwrap();
        let direct_shrink = domain.realloc_class(heap, shrunk_32, k128, k32, 32);
        assert_eq!(direct_shrink, p128);

        os.fault.set(Fault::Never);
        domain.free_sized(heap, direct_shrink, 32, 8);
        assert_eq!(domain.audit().unwrap().live(), 0);
        domain.release_heap(heap);
        domain.collect_domain(true);
    }
}

#[cfg(not(feature = "hardened"))]
#[test]
fn refills_share_the_remaining_budget_across_classes() {
    const MIB: usize = 1 << 20;
    for group_limit in [LINUX.group_limit, 1] {
        for (spares, hit, kib, first_refill) in [
            (16_usize, false, 64, 256),
            (4, false, 64, 256),
            (3, false, 128, 128),
            (2, true, 128, 128),
            (1, true, 128, 2),
            (1, false, 128, 2),
            (0, false, 128, 2),
            (0, false, 64, 256),
        ] {
            let domain = domain(Machine {
                group_limit,
                ..LINUX
            });
            let heap = domain.create_heap();
            let os = domain.os();
            unsafe {
                // Keep one group alive to exercise the batch fallback at limit 1.
                let live: [_; 3] = std::array::from_fn(|_| domain.alloc(heap, MIB, 8));
                assert_eq!(os.refilled.get(), 2 * MIB);
                let blocks: Vec<_> = (0..spares).map(|_| domain.alloc(heap, MIB, 8)).collect();
                domain.collect_domain(true);
                for block in blocks {
                    domain.free(heap, block);
                }
                assert_eq!(domain.stats().cold_bytes, spares * MIB);

                // The first return stays in the lane. A hit leaves its credit
                // behind. Only subsequent returns occupy a shared queue.
                let reused = hit.then(|| domain.alloc(heap, MIB, 8));
                assert_eq!(domain.stats().cold_bytes, (spares - usize::from(hit)) * MIB);

                // Start a fresh run on another heap without touching local credit.
                let other = domain.create_heap();
                let before = os.refilled.get();
                let mut small: Vec<_> = (1..first_refill)
                    .map(|_| domain.alloc(other, kib << 10, 8))
                    .collect();
                assert_eq!(os.refilled.get(), before);
                small.push(domain.alloc(other, kib << 10, 8));
                let expected = match (spares, group_limit) {
                    (4 | 16, _) => 0,
                    (_, 1) => (4 - spares.saturating_sub(1)) * MIB,
                    _ => 2 * MIB,
                };
                assert_eq!(
                    os.refilled.get() - before,
                    expected,
                    "limit {group_limit}, spares {spares}, hit {hit}, {kib} KiB"
                );
                domain.release_heap(other);
                for block in live.into_iter().chain(reused).chain(small) {
                    assert!(!block.is_null());
                    domain.free(heap, block);
                }
                domain.release_heap(heap);
            }
            domain.collect_domain(true);
            assert_eq!(os.mapped(), domain.stats().metadata_bytes);
        }
    }
}

#[cfg(not(feature = "hardened"))]
#[test]
fn previous_run_defers_refill_below_sixteen_mib() {
    const MIB: usize = 1 << 20;
    for (count, hits, expected) in [(15, 0, 0), (15, 2, 0), (16, 0, 2 * MIB)] {
        let domain = domain(LINUX);
        let heap = domain.create_heap();
        let os = domain.os();
        unsafe {
            // Reusing the first block must not inflate the previous run.
            for _ in 0..hits {
                let block = domain.alloc(heap, MIB, 8);
                assert!(!block.is_null());
                domain.free(heap, block);
            }
            let large: Vec<_> = (0..count).map(|_| domain.alloc(heap, MIB, 8)).collect();
            // Empty the queues so only the preceding run can delay the refill.
            domain.collect_domain(true);
            let before = os.refilled.get();
            let small: [_; 2] = std::array::from_fn(|_| domain.alloc(heap, 128 << 10, 8));
            assert_eq!(
                os.refilled.get() - before,
                expected,
                "{count} MiB, {hits} hits"
            );
            for block in large.into_iter().chain(small) {
                assert!(!block.is_null());
                domain.free(heap, block);
            }
            domain.release_heap(heap);
        }
        domain.collect_domain(true);
        assert_eq!(os.mapped(), domain.stats().metadata_bytes);
    }
}

#[cfg(not(feature = "hardened"))]
#[test]
fn exiting_thread_leaves_large_blocks_for_the_next_heap() {
    for size in [64 << 10, 1 << 20] {
        let domain = domain(LINUX);
        let os = domain.os();
        unsafe {
            let first = domain.create_heap();
            let block = domain.alloc(first, size, 8);
            assert!(!block.is_null());
            block.write(42);
            domain.free(first, block);
            let calls = os.calls.get();
            domain.release_heap(first);
            let stats = domain.stats();
            assert_eq!(
                (stats.large_blocks, stats.used_bytes, stats.cold_bytes),
                (0, 0, size)
            );

            let second = domain.create_heap();
            let reused = domain.alloc_zeroed(second, size, 8);
            assert_eq!((reused, os.calls.get()), (block, calls));
            assert_eq!(reused.read(), 0);
            domain.free(second, reused);
            domain.release_heap(second);
        }
        domain.collect_domain(true);
        assert_eq!(os.mapped(), domain.stats().metadata_bytes);
    }
}

#[cfg(not(feature = "hardened"))]
#[test]
fn thread_caches_share_one_limit_and_release_unused_credit() {
    const SIZE: usize = 1 << 20;
    let domain = domain(LINUX);
    let heaps: Vec<_> = (0..40).map(|_| domain.create_heap()).collect();
    unsafe {
        let blocks: Vec<_> = heaps.iter().map(|&h| domain.alloc(h, SIZE, 8)).collect();
        for (&heap, p) in heaps.iter().zip(blocks) {
            assert!(!p.is_null());
            domain.free(heap, p);
        }
        let stats = domain.stats();
        assert_eq!((stats.used_bytes, stats.large_blocks), (0, 0));
        assert_eq!(stats.cold_bytes, 16 << 20);
        for &heap in &heaps {
            domain.collect_thread(heap, true);
        }
        // Thread collection releases the 12 MiB local portion. The other
        // four blocks must still be available to any heap.
        assert_eq!(domain.stats().cold_bytes, 4 * SIZE);
        let calls = domain.os().calls.get();
        let shared: [_; 4] = std::array::from_fn(|_| domain.alloc(heaps[39], SIZE, 8));
        assert_eq!(domain.os().calls.get(), calls);
        assert_eq!(domain.stats().cold_bytes, 0);
        for block in shared {
            domain.free(heaps[39], block);
        }
        for heap in heaps {
            let p = domain.alloc(heap, SIZE, 8);
            domain.free(heap, p);
            domain.release_heap(heap);
        }
        domain.collect_domain(true);
        assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
    }
}

#[cfg(not(feature = "hardened"))]
#[test]
fn light_traffic_returns_idle_pages_and_expired_large_blocks() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    unsafe {
        for class in 0..32 {
            let p = domain.alloc_class(heap, class);
            domain.free_class(heap, p, class);
        }
        assert_eq!(domain.audit().unwrap().active_pages, 32);
        let large = domain.alloc(heap, 1 << 20, 8);
        domain.free(heap, large);
        let anchor = domain.alloc_class(heap, 0);
        for _ in 0..128 {
            domain.os().advance(10);
            for _ in 0..64 {
                let p = domain.alloc_class(heap, 0);
                domain.free(heap, p);
            }
        }
        assert_eq!(domain.audit().unwrap().active_pages, 1);
        assert_eq!(domain.stats().cold_bytes, 0);
        domain.free(heap, anchor);
        domain.release_heap(heap);
        domain.collect_domain(true);
        assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
    }
}

#[cfg(not(feature = "hardened"))]
#[test]
fn four_parked_mib_blocks_leave_room_for_general_slots() {
    for machine in [LINUX, MACOS] {
        let domain = domain(machine);
        let heaps: [_; 4] = std::array::from_fn(|_| domain.create_heap());
        unsafe {
            let round = || {
                for heap in heaps {
                    for size in [1 << 20, 200 << 10] {
                        let p = domain.alloc(heap, size, 8);
                        assert!(!p.is_null());
                        domain.free(heap, p);
                    }
                }
            };
            round();
            let calls = domain.os().calls.get();
            let rounded = (200_usize << 10).next_multiple_of(machine.page_size);
            assert_eq!(domain.stats().cold_bytes, (4 << 20) + rounded);
            round();
            assert_eq!(domain.os().calls.get(), calls);
            for heap in heaps {
                domain.release_heap(heap);
            }
        }
        domain.collect_domain(true);
        assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
    }
}

#[cfg(not(feature = "hardened"))]
#[test]
fn idle_workers_reuse_shared_mib_blocks_without_new_reservations() {
    for workers in [24, 64] {
        let domain = domain(LINUX);
        let heaps: Vec<_> = (0..workers).map(|_| domain.create_heap()).collect();
        unsafe {
            // Keep every heap attached, with only one active at a time.
            // Rotate faster than expiry, including heaps beyond the lane limit.
            let round = || {
                for &heap in &heaps {
                    let p = domain.alloc(heap, 1 << 20, 8);
                    assert!(!p.is_null());
                    domain.free(heap, p);
                }
                domain.os().advance(2);
            };
            round();
            let calls = domain.os().calls.get();
            for _ in 0..8 {
                round();
                assert_eq!(domain.os().calls.get(), calls, "{workers} workers");
                assert!(domain.stats().cold_bytes <= 16 << 20);
            }
            for heap in heaps {
                domain.release_heap(heap);
            }
        }
        domain.collect_domain(true);
        assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
    }
}

#[cfg(not(feature = "hardened"))]
#[test]
fn a_heap_can_claim_a_lane_after_another_heap_exits() {
    let domain = domain(LINUX);
    let mut owners: Vec<_> = (0..32).map(|_| domain.create_heap()).collect();
    let late = domain.create_heap();
    unsafe {
        // Occupy all lanes without charging any local blocks.
        for &heap in owners.iter().chain([&late]) {
            let p = domain.alloc(heap, 200 << 10, 8);
            domain.free(heap, p);
        }
        domain.release_heap(owners.pop().unwrap());
        domain.collect_domain(true);
        let p = domain.alloc(late, 64 << 10, 8);
        domain.free(late, p);
        assert_eq!(domain.stats().cold_bytes, 64 << 10);
        domain.collect_thread(late, true);
        assert_eq!(domain.stats().cold_bytes, 0);
        domain.release_heap(late);
        for heap in owners {
            domain.release_heap(heap);
        }
    }
    domain.collect_domain(true);
    assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
}

#[cfg(not(feature = "hardened"))]
#[test]
fn short_runs_of_two_sizes_reuse_their_reservations() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    unsafe {
        let run = || {
            let blocks =
                [128 << 10, 128 << 10, 1 << 20, 1 << 20].map(|size| domain.alloc(heap, size, 8));
            for p in blocks {
                assert!(!p.is_null());
                domain.free(heap, p);
            }
        };
        run();
        let calls = domain.os().calls.get();
        for _ in 0..8 {
            run();
            assert_eq!(domain.os().calls.get(), calls);
        }
        domain.release_heap(heap);
    }
    domain.collect_domain(true);
    assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
}

#[cfg(not(feature = "hardened"))]
#[test]
fn short_mixed_runs_keep_their_large_blocks_after_warmup() {
    const MIB: usize = 1 << 20;
    for (first, count, second, other, lifo) in [
        (MIB, 4, 128 << 10, 3, true),
        (MIB, 6, 128 << 10, 3, true),
        (MIB, 3, 64 << 10, 3, true),
        (MIB, 3, 64 << 10, 3, false),
        (64 << 10, 3, MIB, 4, true),
    ] {
        check_mixed_run(first, count, second, 0, other, lifo);
    }
}

#[cfg(not(feature = "hardened"))]
#[test]
fn returning_a_full_batch_keeps_mib_blocks_hot() {
    for count in [2, 4, 8] {
        check_mixed_run(1 << 20, count, 64 << 10, 0, 8, true);
    }
}

#[cfg(not(feature = "hardened"))]
#[test]
fn temporary_lane_hits_do_not_displace_live_mib_blocks_on_return() {
    for (count, temporary, kib, held) in [
        (8, 300, 64, 8),
        (8, 70, 256, 2),
        (8, 140, 128, 2),
        (4, 300, 64, 8),
    ] {
        check_mixed_run(1 << 20, count, kib << 10, temporary, held, true);
    }
}

#[cfg(not(feature = "hardened"))]
fn check_mixed_run(
    first: usize,
    count: usize,
    second: usize,
    temporary: usize,
    other: usize,
    lifo: bool,
) {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    unsafe {
        // With no new mappings or purges, a full write faults only
        // on the first use of each block, including unused group pieces.
        let mut touched = std::collections::HashSet::new();
        let mut run = || {
            let mut faults = 0;
            let mut alloc = |size| {
                let block = domain.alloc(heap, size, 8);
                assert!(!block.is_null());
                if touched.insert(block.addr()) {
                    faults += size / LINUX.page_size;
                }
                block
            };
            let mut blocks: Vec<_> = (0..count).map(|_| alloc(first)).collect();
            for _ in 0..temporary {
                domain.free(heap, alloc(second));
            }
            blocks.extend((0..other).map(|_| alloc(second)));
            if lifo {
                blocks.reverse();
            }
            for block in blocks {
                domain.free(heap, block);
            }
            faults
        };
        run();
        run(); // Rotate through any unused 1 MiB piece.
        let os = domain.os();
        let before = (os.calls.get(), os.purges.get());
        for _ in 0..8 {
            assert_eq!(
                run(),
                0,
                "{count} × {first} + {temporary} temporary and {other} held × {second}, lifo={lifo}"
            );
            assert_eq!((os.calls.get(), os.purges.get()), before);
        }
        domain.release_heap(heap);
    }
    domain.collect_domain(true);
    assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
}

#[test]
fn page_budget_follows_the_number_of_attached_heaps() {
    for machine in [LINUX, MACOS, WINDOWS] {
        let domain = domain(machine);
        let heaps: [_; 8] = std::array::from_fn(|_| domain.create_heap());
        assert!(heaps.iter().all(|heap| !heap.is_null()));
        // SAFETY: this test is the only user of the domain and all its heaps.
        unsafe {
            let heap = heaps[0];
            let mut blocks = Vec::new();
            for class in (0..16).chain(FIRST_MEDIUM_CLASS..FIRST_MEDIUM_CLASS + 4) {
                let ptr = domain.alloc_class(heap, class);
                assert!(!ptr.is_null());
                blocks.push((ptr, class));
            }
            let totals = domain.audit().unwrap();
            assert_eq!(totals.live(), blocks.len());
            if machine.compact_heaps && !cfg!(feature = "hardened") {
                assert!(totals.active_pages <= 5, "{totals:?}");
                assert!(totals.active_medium <= 1, "{totals:?}");
                assert!(totals.active_bytes <= 512 << 10, "{totals:?}");
            } else {
                assert_eq!(totals.active_pages, blocks.len());
            }
            // Cross-heap returns can target pages that the clock evicted.
            for (ptr, class) in blocks {
                domain.free_class(heaps[1], ptr, class);
            }
            for other in &heaps[1..] {
                domain.release_heap(*other);
            }
            for class in 16..32 {
                let ptr = domain.alloc_class(heap, class);
                assert!(!ptr.is_null());
                domain.free_class(heap, ptr, class);
            }
            let totals = domain.audit().unwrap();
            assert_eq!(totals.live(), 0);
            assert!(totals.active_pages >= 16, "{totals:?}");
            domain.release_heap(heap);
        }
        domain.collect_domain(true);
        assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
    }
}

#[cfg(not(feature = "hardened"))]
#[test]
fn sustained_class_changes_restore_the_full_cache_until_recycling() {
    let domain = domain(LINUX);
    let heaps: [_; 8] = std::array::from_fn(|_| domain.create_heap());
    assert!(heaps.iter().all(|heap| !heap.is_null()));
    // SAFETY: all heaps are local to this test.
    unsafe {
        let cycle = |heap, steps| {
            for i in 0..steps {
                let class = i % 16;
                let ptr = domain.alloc_class(heap, class);
                assert!(!ptr.is_null());
                domain.free_class(heap, ptr, class);
            }
            domain.audit().unwrap().active_pages
        };
        assert!(cycle(heaps[0], 16) <= 5);
        assert_eq!(cycle(heaps[0], 4096), 16);
        domain.release_heap(heaps[0]);
        let fresh = domain.create_heap();
        assert!(!fresh.is_null());
        assert!(cycle(fresh, 16) <= 5);
        domain.release_heap(fresh);
        for heap in &heaps[1..] {
            domain.release_heap(*heap);
        }
    }
    domain.collect_domain(true);
    assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
}

#[cfg(not(feature = "hardened"))]
#[test]
fn workers_cache_repeated_large_sizes_and_release_one_offs() {
    let domain = domain(LINUX);
    let heaps: [_; 8] = std::array::from_fn(|_| domain.create_heap());
    assert!(heaps.iter().all(|heap| !heap.is_null()));
    // SAFETY: blocks are returned exactly once, with all heaps owned here.
    unsafe {
        let round = |size| {
            let ptr = domain.alloc(heaps[0], size, 8);
            assert!(!ptr.is_null());
            domain.free(heaps[0], ptr);
        };
        let alternate = || {
            round(44 << 10);
            round(200 << 10);
        };
        alternate();
        assert_eq!(domain.stats().large_blocks, 0);
        assert_eq!(domain.stats().cold_bytes, 0);
        alternate();
        round(1 << 20);
        let calls = domain.os().calls.get();
        alternate();
        round(1 << 20);
        assert_eq!(domain.os().calls.get(), calls);

        // A size from an earlier burst should need fresh evidence of reuse.
        domain.collect_domain(true);
        for _ in 0..256 {
            let ptr = domain.alloc(heaps[0], 24, 8);
            assert!(!ptr.is_null());
            domain.free(heaps[0], ptr);
        }
        let cold = domain.stats().cold_bytes;
        round(44 << 10);
        assert_eq!(domain.stats().cold_bytes, cold);

        // A detached heap is a read-only sentinel, including on this path.
        let ptr = domain.alloc(heaps[0], 200 << 10, 8);
        assert!(!ptr.is_null());
        domain.free(forge_allocator_core::ThreadHeap::detached(), ptr);
        assert_eq!(domain.stats().large_blocks, 0);
        for heap in heaps {
            domain.release_heap(heap);
        }
    }
    domain.collect_domain(true);
    assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
}
