//! Linux huge-page policy for small-object segments and direct reservations.
#![cfg(target_os = "linux")]

use forge_alloc_core::Domain;
use forge_alloc_core::os::{OsVm, Reservation};
use forge_alloc_os::SystemOs;

// Read the policy even on hosts where the kernel does not promote pages.
fn no_huge_pages(address: usize) -> bool {
    let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
    let mut lines = smaps.lines();
    lines
        .find(|line| {
            let Some((lo, hi)) = line
                .split_whitespace()
                .next()
                .and_then(|s| s.split_once('-'))
            else {
                return false;
            };
            (usize::from_str_radix(lo, 16).unwrap()..usize::from_str_radix(hi, 16).unwrap())
                .contains(&address)
        })
        .unwrap();
    let flags = lines.find(|line| line.starts_with("VmFlags:")).unwrap();
    flags.split_whitespace().any(|flag| flag == "nh")
}

#[test]
fn segment_pages_stay_sparse_without_changing_direct_reservations() {
    const SEGMENT: usize = 4 << 20;
    // The hint is optional on kernels built without THP support.
    let Some(probe) = SystemOs.reserve_batch(SEGMENT, SEGMENT) else {
        return;
    };
    // SAFETY: the single piece still belongs to this test.
    unsafe {
        SystemOs.release(Reservation {
            base: probe,
            start: probe,
            size: SEGMENT,
        });
    }

    static DOMAIN: Domain<SystemOs> = Domain::new(SystemOs);
    let heap = DOMAIN.create_heap();
    assert!(!heap.is_null());
    // SAFETY: only this thread owns the heap and its live allocation.
    unsafe {
        let block = DOMAIN.alloc(heap, 16 << 10, 8);
        assert!(!block.is_null());
        block.write(1);
        // Medium pages start at the high end, beyond the directory guards.
        assert!(block.addr() % SEGMENT >= SEGMENT / 2);
        assert!(no_huge_pages(block.addr()));
        DOMAIN.free(heap, block);
        DOMAIN.release_heap(heap);
    }
    DOMAIN.collect_domain(true);

    // Size and alignment alone do not identify a segment.
    let direct = SystemOs.reserve(SEGMENT, SEGMENT).unwrap();
    let disabled = no_huge_pages(direct.start.addr().get());
    // SAFETY: the reservation has no users.
    unsafe { SystemOs.release(direct) };
    assert!(!disabled);
}

#[test]
fn large_groups_keep_huge_pages_until_the_batch_fallback() {
    const SIZE: usize = 64 << 10;
    for batch in [false, true] {
        let total = if batch { 4 << 20 } else { 2 << 20 };
        let base = if batch {
            // Kernels without MADV_NOHUGEPAGE can refuse the batch.
            let Some(base) = SystemOs.reserve_batch(total, SIZE) else {
                continue;
            };
            base
        } else {
            SystemOs.reserve_group(total, SIZE).unwrap()
        };
        let disabled = no_huge_pages(base.addr().get());
        // SAFETY: all pieces are still ours and independently releasable.
        for offset in (0..total).step_by(SIZE) {
            unsafe {
                let start = base.add(offset);
                SystemOs.release(Reservation {
                    base: start,
                    start,
                    size: SIZE,
                });
            }
        }
        assert_eq!(disabled, batch);
    }
}
