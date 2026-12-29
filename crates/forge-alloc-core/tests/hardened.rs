//! Dedicated security tests for the `hardened` allocator profile in `Sim`.
#![cfg(feature = "hardened")]

mod common;

use common::*;
use forge_alloc_core::{Domain, EntropyQuality, class_stride, size_class, usable_stride};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

fn domain(machine: Machine) -> Rc<Domain<Sim>> {
    Rc::new(Domain::new(Sim::new(machine)))
}

#[test]
fn immediate_and_delayed_double_free_abort() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    unsafe {
        let a = domain.alloc(heap, 64, 8);
        let b = domain.alloc(heap, 64, 8);
        let c = domain.alloc(heap, 64, 8);

        // Immediate double-free while `a` sits in quarantine.
        domain.free_sized(heap, a, 64, 8);
        assert!(catch_unwind(AssertUnwindSafe(|| domain.free_sized(heap, a, 64, 8))).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| domain.free(heap, a))).is_err());

        // Delayed double-free after other allocations, frees, and quarantine drain into local list.
        let d = domain.alloc(heap, 64, 8);
        domain.free_sized(heap, b, 64, 8);
        domain.collect_thread(heap, false);
        assert!(catch_unwind(AssertUnwindSafe(|| domain.free_sized(heap, a, 64, 8))).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| domain.free(heap, b))).is_err());

        domain.free_sized(heap, c, 64, 8);
        domain.free_sized(heap, d, 64, 8);
        assert_eq!(domain.audit().unwrap().live(), 0);
        domain.release_heap(heap);
        domain.collect_domain(true);
    }
}

#[test]
fn interior_and_misaligned_pointers_abort() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    unsafe {
        let small = domain.alloc(heap, 64, 8);
        let stride = class_stride(size_class(64, 8).unwrap());
        for off in [1usize, 7, 8, stride - 1] {
            let bad = small.add(off);
            assert!(
                catch_unwind(AssertUnwindSafe(|| domain.free_sized(heap, bad, 64, 8))).is_err(),
                "free_sized must abort on interior pointer +{off}"
            );
            assert!(
                catch_unwind(AssertUnwindSafe(|| domain.free(heap, bad))).is_err(),
                "free must abort on interior pointer +{off}"
            );
            assert!(
                catch_unwind(AssertUnwindSafe(|| domain.realloc(heap, bad, 64, 8, 128))).is_err(),
                "realloc must abort on interior pointer +{off}"
            );
        }
        domain.free_sized(heap, small, 64, 8);

        // Interior pointer on the first page of a large block must also abort.
        let large = domain.alloc(heap, 64 << 10, 8);
        let bad_large = large.add(1);
        assert!(catch_unwind(AssertUnwindSafe(|| domain.free(heap, bad_large))).is_err());
        assert!(
            catch_unwind(AssertUnwindSafe(|| domain.realloc(
                heap,
                bad_large,
                64 << 10,
                8,
                128 << 10
            )))
            .is_err()
        );
        domain.free_sized(heap, large, 64 << 10, 8);

        domain.release_heap(heap);
        domain.collect_domain(true);
    }
}

#[test]
fn tail_canary_overwrite_aborts_on_free_and_realloc() {
    let class = size_class(64, 8).unwrap();
    let stride = class_stride(class);
    let usable = usable_stride(stride);
    assert_eq!(usable, stride - 8);

    // 1. Corrupt 1 byte past `stride - 8` -> aborts on `free_sized`.
    {
        let domain = domain(LINUX);
        let heap = domain.create_heap();
        unsafe {
            let p = domain.alloc(heap, 64, 8);
            p.write_bytes(0x55, usable);
            let old_canary_byte = p.add(usable).read();
            p.add(usable).write(old_canary_byte ^ 0x01);
            assert!(catch_unwind(AssertUnwindSafe(|| domain.free_sized(heap, p, 64, 8))).is_err());
            // Restore for clean teardown in Sim.
            p.add(usable).write(old_canary_byte);
            domain.release_heap(heap);
        }
    }

    // 2. Corrupt 1 byte past `stride - 8` -> aborts on `realloc` (both same-class and growth).
    {
        let domain = domain(LINUX);
        let heap = domain.create_heap();
        unsafe {
            let p = domain.alloc(heap, 64, 8);
            let old_canary_byte = p.add(usable).read();
            p.add(usable).write(old_canary_byte ^ 0x80);
            assert!(
                catch_unwind(AssertUnwindSafe(|| domain.realloc(heap, p, 64, 8, 60))).is_err(),
                "same-class realloc must verify canary"
            );
            assert!(
                catch_unwind(AssertUnwindSafe(|| domain.realloc(heap, p, 64, 8, 256))).is_err(),
                "growing realloc must verify canary"
            );
            assert!(
                catch_unwind(AssertUnwindSafe(|| domain.resize_in_place(p, 60))).is_err(),
                "resize_in_place must verify canary"
            );
            // Restore canary so normal free succeeds and leaves clean accounting.
            p.add(usable).write(old_canary_byte);
            domain.free_sized(heap, p, 64, 8);
            assert_eq!(domain.audit().unwrap().live(), 0);
            domain.release_heap(heap);
            domain.collect_domain(true);
        }
    }
}

#[test]
fn freed_memory_is_scrubbed_and_quarantine_delays_reuse_and_drains_on_oom() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    let os = domain.os();
    let class = size_class(64, 8).unwrap();
    let usable = usable_stride(class_stride(class));
    unsafe {
        // Fill a block with secret bytes and free it.
        let secret_block = domain.alloc(heap, 64, 8);
        secret_block.write_bytes(0xDE, usable);
        domain.free_sized(heap, secret_block, 64, 8);

        // Immediately after free, the slot bytes must already be scrubbed to zero.
        let raw_after_free = std::slice::from_raw_parts(secret_block, usable);
        assert!(
            raw_after_free.iter().all(|&b| b == 0),
            "freed block payload was not scrubbed"
        );

        // Quarantine must delay reuse: the very next allocation must NOT return `secret_block`.
        let next = domain.alloc(heap, 64, 8);
        assert_ne!(next, secret_block);

        // Drain quarantine into the local free list (while `next` keeps the page active),
        // then reallocate and confirm we get `secret_block` back completely zeroed (no secret
        // bytes and no leaked freelist link word).
        domain.collect_thread(heap, false);
        let reallocated = domain.alloc(heap, 64, 8);
        assert_eq!(reallocated, secret_block);
        let raw_reallocated = std::slice::from_raw_parts(reallocated, usable);
        assert!(
            raw_reallocated.iter().all(|&b| b == 0),
            "reallocated block leaked non-zero bytes"
        );
        domain.free_sized(heap, reallocated, 64, 8);
        domain.free_sized(heap, next, 64, 8);

        // OOM pressure drains quarantine cleanly so allocation succeeds without new OS mappings.
        let cap_per_page = (64 << 10) / class_stride(class);
        domain.collect_thread(heap, true);
        domain.collect_domain(true);

        // Allocate an entire page of class 64 so no fresh batch remains, then free half into
        // quarantine and turn on total OS failure.
        let mut page_blocks: Vec<*mut u8> = (0..cap_per_page)
            .map(|_| domain.alloc(heap, 64, 8))
            .collect();
        let half = page_blocks.split_off(cap_per_page / 2);
        for p in half {
            domain.free_sized(heap, p, 64, 8);
        }
        assert!(domain.audit().unwrap().quarantined >= cap_per_page / 2);

        os.fault.set(Fault::From(os.calls.get()));
        let rescued = domain.alloc(heap, 64, 8);
        assert!(
            !rescued.is_null(),
            "OOM relief must drain quarantine and satisfy allocation without OS calls"
        );
        os.fault.set(Fault::Never);

        domain.free_sized(heap, rescued, 64, 8);
        for p in page_blocks {
            domain.free_sized(heap, p, 64, 8);
        }
        domain.release_heap(heap);
        domain.collect_domain(true);
        assert_eq!(domain.stats().segments, 0);
        assert_eq!(os.mapped(), domain.stats().metadata_bytes);
    }
}

#[test]
fn large_blocks_have_bilateral_guards_and_zero_leaks_on_faults() {
    for machine in [LINUX, MACOS, WINDOWS, STRICT] {
        let domain = domain(machine);
        let heap = domain.create_heap();
        let os = domain.os();
        let page = machine.page_size;
        unsafe {
            for &(size, align) in &[(40_000usize, 8usize), (100_000, 65536), (32_765, 8)] {
                let p = domain.alloc(heap, size, align);
                assert!(!p.is_null(), "{machine:?} size={size} align={align}");
                assert_eq!(p.addr() % align, 0);
                let cap = domain.usable_size(p);
                assert!(cap >= size && cap.is_multiple_of(page));

                // Both leading and trailing flanks must be `Access::Guarded`.
                os.assert_guarded(p.addr() - page, page);
                os.assert_usable(p, cap);
                os.assert_guarded(p.addr() + cap, page);

                // Write secret payload, free into Spare, reallocate same large size from Spare,
                // and verify it is scrubbed and still bilaterally guarded.
                p.write_bytes(0xCC, cap);
                domain.free_sized(heap, p, size, align);
                let reused = domain.alloc(heap, size, align);
                assert!(!reused.is_null());
                let reused_cap = domain.usable_size(reused);
                let reused_bytes = std::slice::from_raw_parts(reused, reused_cap);
                assert!(
                    reused_bytes.iter().all(|&b| b == 0),
                    "reused large block leaked old payload bytes"
                );
                os.assert_guarded(reused.addr() - page, page);
                os.assert_usable(reused, reused_cap);
                os.assert_guarded(reused.addr() + reused_cap, page);

                // Shrink in place and verify the trailing guard moves tightly.
                if reused_cap > page {
                    assert!(domain.resize_in_place(reused, page));
                    assert_eq!(domain.usable_size(reused), page);
                    os.assert_guarded(reused.addr() - page, page);
                    os.assert_usable(reused, page);
                    os.assert_guarded(reused.addr() + page, page);
                }
                domain.free(heap, reused);
            }
            domain.release_heap(heap);
            domain.collect_domain(true);
            assert_eq!(domain.stats().large_blocks, 0);
            assert_eq!(os.mapped(), domain.stats().metadata_bytes);
        }
    }

    // Fault injection at EVERY call during large-block reservation + leading guard + commit +
    // trailing guard must fail cleanly with zero leaked mappings.
    for machine in [LINUX, MACOS, WINDOWS, STRICT] {
        for fault_idx in 0..8 {
            let domain = domain(machine);
            let heap = domain.create_heap();
            let os = domain.os();
            let base_calls = os.calls.get();
            os.fault.set(Fault::From(base_calls + fault_idx));
            unsafe {
                let p = domain.alloc(heap, 80_000, 16384);
                if !p.is_null() {
                    let cap = domain.usable_size(p);
                    os.assert_guarded(p.addr() - machine.page_size, machine.page_size);
                    os.assert_guarded(p.addr() + cap, machine.page_size);
                    domain.free_sized(heap, p, 80_000, 16384);
                }
                os.fault.set(Fault::Never);
                domain.release_heap(heap);
                domain.collect_domain(true);
                assert_eq!(domain.stats().large_blocks, 0);
                assert_eq!(
                    os.mapped(),
                    domain.stats().metadata_bytes,
                    "{machine:?} fault_idx={fault_idx}: leaked mapping"
                );
            }
        }
    }
}

#[test]
fn weak_entropy_aborts_under_hardened() {
    let sim = Sim::new(LINUX);
    sim.entropy_quality.set(EntropyQuality::WeakFallback);
    let domain = Rc::new(Domain::new(sim));
    let res = catch_unwind(AssertUnwindSafe(|| domain.create_heap()));
    assert!(res.is_err(), "hardened mode must abort on WeakFallback entropy");
}

#[test]
fn large_double_free_aborts_via_atomic_radix_claim() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    unsafe {
        // 1. Large block small enough to enter `Spare` (1 MiB).
        let p = domain.alloc(heap, 1 << 20, 4096);
        assert!(!p.is_null());
        assert_eq!(domain.stats().large_blocks, 1);
        domain.free_sized(heap, p, 1 << 20, 4096);
        assert_eq!(domain.stats().large_blocks, 0);
        assert!(
            catch_unwind(AssertUnwindSafe(|| domain.free_sized(heap, p, 1 << 20, 4096))).is_err(),
            "large double-free (after entering Spare) must abort"
        );
        assert!(
            catch_unwind(AssertUnwindSafe(|| domain.free(heap, p))).is_err(),
            "large untyped double-free must abort"
        );
        assert_eq!(domain.stats().large_blocks, 0);

        // 2. Large block exceeding spare cap (20 MiB -> direct release).
        let big = domain.alloc(heap, 20 << 20, 4096);
        assert!(!big.is_null());
        assert_eq!(domain.stats().large_blocks, 1);
        domain.free(heap, big);
        assert_eq!(domain.stats().large_blocks, 0);
        assert!(
            catch_unwind(AssertUnwindSafe(|| domain.free(heap, big))).is_err(),
            "large double-free (after direct release) must abort"
        );
        assert_eq!(domain.stats().large_blocks, 0);

        domain.release_heap(heap);
        domain.collect_domain(true);
        assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
    }
}

#[test]
fn recycled_cold_page_bump_allocation_does_not_leak_freelist_links() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    let class64 = size_class(64, 8).unwrap();
    let usable64 = usable_stride(class_stride(class64));
    let class128 = size_class(128, 8).unwrap();
    let usable128 = usable_stride(class_stride(class128));
    unsafe {
        // Reproduce exact PoC: allocate 8 x 64 B blocks, free in order, force page into Cold
        // (draining quarantine writes encoded free-list links into every freed slot), then
        // reallocate from the recycled cold page via the bump path.
        let mut ptrs = Vec::with_capacity(8);
        for _ in 0..8 {
            let p = domain.alloc(heap, 64, 8);
            assert!(!p.is_null());
            p.write_bytes(0xEE, usable64);
            ptrs.push(p);
        }
        for p in ptrs {
            domain.free_sized(heap, p, 64, 8);
        }
        domain.collect_thread(heap, true);
        assert!(domain.stats().cold_bytes >= 64 << 10);

        // Reuse the cold page for the same size class: every byte (including bytes 0..8) must be 0.
        let mut reused = Vec::with_capacity(8);
        for _ in 0..8 {
            let q = domain.alloc(heap, 64, 8);
            assert!(!q.is_null());
            let slice = std::slice::from_raw_parts(q, usable64);
            assert!(
                slice.iter().all(|&b| b == 0),
                "recycled cold page leaked non-zero bytes (first 8 bytes: {:02x?})",
                &slice[..8]
            );
            reused.push(q);
        }
        for q in reused {
            domain.free_sized(heap, q, 64, 8);
        }
        domain.collect_thread(heap, true);

        // Reuse the same cold page for a different size class (128 B): old link words must not
        // appear at arbitrary offsets inside the new class slots either.
        let r = domain.alloc(heap, 128, 8);
        assert!(!r.is_null());
        let slice128 = std::slice::from_raw_parts(r, usable128);
        assert!(
            slice128.iter().all(|&b| b == 0),
            "reassigned cold page leaked non-zero bytes into new class"
        );
        domain.free_sized(heap, r, 128, 8);

        domain.release_heap(heap);
        domain.collect_domain(true);
        assert_eq!(domain.stats().segments, 0);
        assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
    }
}

#[test]
fn sparse_large_release_and_trim_do_not_fault_untouched_pages_while_spare_scrubs() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    let os = domain.os();
    let page = LINUX.page_size;
    unsafe {
        // 1. Large block above the 16 MiB spare cap goes straight to `OsVm::release` without
        // touching or scrubbing untouched sparse pages.
        let big_size = 20 << 20;
        let big = domain.alloc(heap, big_size, page);
        assert!(!big.is_null());
        let big_cap = domain.usable_size(big);
        big.write_bytes(0x55, page);
        os.watch_untouched(big.add(page), big_cap - page);
        // `Sim::release` asserts every watched page is still untouched.
        domain.free(heap, big);
        assert_eq!(domain.stats().cold_bytes, 0);

        // 2. Large block within the spare cap (256 KiB) IS scrubbed before entering `Spare` and
        // returns all-zero bytes on reuse.
        let mid_size = 256 << 10;
        let mid = domain.alloc(heap, mid_size, page);
        assert!(!mid.is_null());
        mid.write_bytes(0xCC, mid_size);
        domain.free_sized(heap, mid, mid_size, page);
        assert_eq!(domain.stats().cold_bytes, mid_size);
        let reused = domain.alloc(heap, mid_size, page);
        assert_eq!(reused, mid);
        assert!(
            std::slice::from_raw_parts(reused, mid_size)
                .iter()
                .all(|&b| b == 0),
            "large block reused from Spare must be scrubbed"
        );
        domain.free_sized(heap, reused, mid_size, page);

        // 3. Large in-place shrink (`trim`) scrubs ONLY the retained tail inside the last kept
        // OS page (`[5000..8192)`), and NEVER touches pages about to be trimmed (`[12288..65536)`).
        let shrink_size = 64 << 10;
        let s = domain.alloc(heap, shrink_size, page);
        assert!(!s.is_null());
        s.write_bytes(0x77, 2 * page);
        os.watch_untouched(s.add(3 * page), shrink_size - 3 * page);
        assert!(domain.resize_in_place(s, 5000));
        assert_eq!(domain.usable_size(s), 2 * page);
        assert!(std::slice::from_raw_parts(s, 5000).iter().all(|&b| b == 0x77));
        assert!(
            std::slice::from_raw_parts(s.add(5000), 2 * page - 5000)
                .iter()
                .all(|&b| b == 0),
            "retained tail bytes in last kept page must be scrubbed on large shrink"
        );
        os.assert_guarded(s.addr() + 2 * page, page);
        domain.free(heap, s);

        domain.release_heap(heap);
        domain.collect_domain(true);
        assert_eq!(domain.stats().large_blocks, 0);
        assert_eq!(os.mapped(), domain.stats().metadata_bytes);
    }
}

#[test]
fn small_in_place_shrink_scrubs_tail_and_preserves_canary() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    let class = size_class(128, 8).unwrap();
    let usable = usable_stride(class_stride(class));
    unsafe {
        // 1. In-place shrink via `realloc` (128 -> 96 stays in the same slot).
        let p = domain.alloc(heap, 128, 8);
        assert!(!p.is_null());
        p.write_bytes(0xAB, usable);
        let q = domain.realloc(heap, p, 128, 8, 96);
        assert_eq!(q, p);
        assert!(std::slice::from_raw_parts(q, 96).iter().all(|&b| b == 0xAB));
        assert!(
            std::slice::from_raw_parts(q.add(96), usable - 96)
                .iter()
                .all(|&b| b == 0),
            "in-place small realloc shrink must scrub released tail bytes"
        );
        // Freeing verifies the trailing 8-byte canary is still intact.
        domain.free_sized(heap, q, 96, 8);

        // 2. In-place shrink via `resize_in_place` (128 -> 80).
        let r = domain.alloc(heap, 128, 8);
        assert!(!r.is_null());
        r.write_bytes(0xCD, usable);
        assert!(domain.resize_in_place(r, 80));
        assert!(std::slice::from_raw_parts(r, 80).iter().all(|&b| b == 0xCD));
        assert!(
            std::slice::from_raw_parts(r.add(80), usable - 80)
                .iter()
                .all(|&b| b == 0),
            "in-place small resize_in_place shrink must scrub released tail bytes"
        );
        domain.free_sized(heap, r, 80, 8);

        assert_eq!(domain.audit().unwrap().live(), 0);
        domain.release_heap(heap);
        domain.collect_domain(true);
    }
}

#[test]
fn class_helpers_reject_bytes_exceeding_usable_stride() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    let k64 = size_class(64, 8).unwrap();
    let k96 = size_class(96, 8).unwrap();
    let stride64 = class_stride(k64);
    let usable64 = usable_stride(stride64);
    let stride96 = class_stride(k96);
    assert!(stride64 > usable64);

    unsafe {
        // `alloc_zeroed_class` must abort if `bytes > usable_stride(class_stride(k))`.
        assert!(
            catch_unwind(AssertUnwindSafe(|| domain.alloc_zeroed_class(heap, k64, stride64)))
                .is_err(),
            "alloc_zeroed_class must reject bytes exceeding usable_stride"
        );

        // `realloc_class` must abort if `copy_bytes` exceeds old or new `usable_stride`.
        let p = domain.alloc_class(heap, k64);
        assert!(!p.is_null());
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                domain.realloc_class(heap, p, k64, k96, stride64)
            }))
            .is_err(),
            "realloc_class must reject copy_bytes > old_usable"
        );
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                domain.realloc_class(heap, p, k64, k96, stride96)
            }))
            .is_err(),
            "realloc_class must reject copy_bytes > new_usable"
        );
        domain.free_class(heap, p, k64);

        assert_eq!(domain.audit().unwrap().live(), 0);
        domain.release_heap(heap);
        domain.collect_domain(true);
    }
}

#[test]
fn large_page_aligned_interior_pointer_free_aborts_without_clearing_entry() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    let page = LINUX.page_size;
    assert_eq!(page, 4096);
    unsafe {
        let size = 64 << 10;
        let p = domain.alloc(heap, size, page);
        assert!(!p.is_null());
        assert_eq!(domain.stats().large_blocks, 1);

        let interior = p.add(4096);
        assert!(
            catch_unwind(AssertUnwindSafe(|| domain.free(heap, interior))).is_err(),
            "free on page-aligned interior large pointer must abort"
        );
        assert!(
            catch_unwind(AssertUnwindSafe(|| domain.free_sized(heap, interior, size, page)))
                .is_err(),
            "free_sized on page-aligned interior large pointer must abort"
        );

        // The live large entry at `p` must remain intact and free cleanly.
        assert_eq!(domain.stats().large_blocks, 1);
        assert_eq!(domain.usable_size(p), size);
        domain.free_sized(heap, p, size, page);
        assert_eq!(domain.stats().large_blocks, 0);

        domain.release_heap(heap);
        domain.collect_domain(true);
        assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
    }
}

#[test]
fn spare_large_uaf_write_does_not_survive_alloc_zeroed() {
    let domain = domain(LINUX);
    let heap = domain.create_heap();
    let page = LINUX.page_size;
    unsafe {
        let size = 256 << 10;
        let p = domain.alloc(heap, size, page);
        assert!(!p.is_null());
        p.write_bytes(0xAA, size);
        domain.free_sized(heap, p, size, page);
        assert_eq!(domain.stats().cold_bytes, size);

        // Simulate a use-after-free write while the block sits in `Spare`.
        p.write_bytes(0x5A, 64);
        p.add(size - 64).write_bytes(0x5A, 64);

        // A subsequent `alloc_zeroed` reusing the same `Spare` block must re-zero it.
        let reused = domain.alloc_zeroed(heap, size, page);
        assert_eq!(reused, p);
        assert!(
            std::slice::from_raw_parts(reused, size)
                .iter()
                .all(|&b| b == 0),
            "UAF write in Spare-cached large block survived alloc_zeroed"
        );

        domain.free_sized(heap, reused, size, page);
        domain.release_heap(heap);
        domain.collect_domain(true);
        assert_eq!(domain.stats().large_blocks, 0);
        assert_eq!(domain.os().mapped(), domain.stats().metadata_bytes);
    }
}
