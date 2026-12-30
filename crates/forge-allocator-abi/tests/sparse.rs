//! Keep process-wide RSS checks isolated from other allocator tests.
#![cfg(all(target_os = "linux", not(feature = "hardened")))]

use forge_allocator_abi::ForgeAlloc;
use std::hint::black_box;

#[global_allocator]
static GLOBAL: ForgeAlloc = ForgeAlloc::new();

const MIB: usize = 1 << 20;
// RSS, maps and the spare cache are shared even when running ignored tests.
static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn proc_bytes(path: &str, field: &str) -> usize {
    let status = std::fs::read_to_string(path).unwrap();
    let kb = status.lines().find_map(|s| s.strip_prefix(field)).unwrap();
    kb.split_whitespace()
        .next()
        .unwrap()
        .parse::<usize>()
        .unwrap()
        * 1024
}

fn rss() -> usize {
    proc_bytes("/proc/self/status", "VmRSS:")
}

fn reset() {
    GLOBAL.collect_thread(true);
    GLOBAL.collect_domain(true);
}

#[test]
fn large_buffers_fault_only_the_pages_written() {
    let _alone = ALONE.lock().unwrap();
    // Isolate the measurement from the warm-up allocations.
    let warm: Vec<_> = (0..20_000).map(|i| vec![i as u8; i % 513 + 1]).collect();
    drop(black_box(warm));
    reset();
    let before = rss();
    let zeros: Vec<_> = (0..1000).map(|_| vec![0u8; MIB]).collect();
    for buffer in black_box(&zeros) {
        assert!(buffer.chunks(4096).all(|page| page == [0; 4096]));
    }
    let used = rss().saturating_sub(before);
    assert!(used < 50 * MIB, "zeroed buffers added {used} bytes");
    drop(black_box(zeros));
    reset();

    // Keep just one dirty candidate, regardless of which half was handed out.
    let dirty = black_box(vec![0xa5u8; MIB]);
    let address = dirty.as_ptr();
    reset();
    drop(dirty);
    let clean = black_box(vec![0u8; MIB]);
    assert_eq!(clean.as_ptr(), address);
    assert!(clean.iter().all(|&byte| byte == 0));
    drop(clean);
    reset();

    // Test both immediate writes and writes after Linux has had a chance
    // to merge adjacent reservations into a huge-page-sized range.
    let page = forge_allocator_os::platform().unwrap().page_size;
    for batch in [1, 1000] {
        let before = rss();
        let mut sparse = Vec::with_capacity(1000);
        for first in (0..1000).step_by(batch) {
            sparse.resize_with(first + batch, || Vec::with_capacity(MIB));
            for buffer in &mut sparse[first..] {
                buffer.extend_from_slice(&[42u8; 200]);
            }
        }
        let used = rss().saturating_sub(before);
        assert!(
            used < 60 * MIB + 1000 * page.saturating_sub(4096),
            "sparse writes in batches of {batch} added {used} bytes"
        );
        drop(black_box(sparse));
        reset();
    }
}

#[test]
fn sparse_writes_with_an_unrelated_shared_spare() {
    let _alone = ALONE.lock().unwrap();
    let page = forge_allocator_os::platform().unwrap().page_size;
    let mut buffers = Vec::with_capacity(1000);
    reset();
    // This size goes into a general slot. Keep it there throughout the run.
    let spare = black_box(vec![42u8; 200 << 10]);
    let address = spare.as_ptr();
    drop(spare);
    let before = rss();
    buffers.resize_with(1000, || Vec::with_capacity(MIB));
    // Defer all writes so adjacent individual mappings could form huge pages.
    for buffer in &mut buffers {
        buffer.extend_from_slice(&[42u8; 200]);
    }
    let used = rss().saturating_sub(before);
    assert!(
        used < 60 * MIB + 1000 * page.saturating_sub(4096),
        "sparse writes with a 200 KiB spare added {used} bytes"
    );
    let reused = black_box(Vec::<u8>::with_capacity(200 << 10));
    assert_eq!(reused.as_ptr(), address);
    drop(black_box((buffers, reused)));
    reset();
}

#[test]
fn sparse_writes_after_a_large_cache_hit() {
    let _alone = ALONE.lock().unwrap();
    let page = forge_allocator_os::platform().unwrap().page_size;
    let check = || {
        let before = rss();
        let mut buffers: Vec<_> = (0..1000).map(|_| vec![0u8; MIB]).collect();
        for buffer in &mut buffers {
            buffer[..200].fill(42);
        }
        let used = rss().saturating_sub(before);
        assert!(
            used < 60 * MIB + 1000 * page.saturating_sub(4096),
            "sparse writes after a cache hit added {used} bytes"
        );
        drop(black_box(buffers));
    };

    // The first buffer reuses the dropped block and leaves unused lane credit.
    reset();
    drop(black_box(vec![0u8; MIB]));
    check();
    reset();

    // Keep the hit live while a different thread makes the same requests.
    let first = black_box(vec![0u8; MIB]);
    let address = first.as_ptr();
    drop(first);
    let held = black_box(vec![0u8; MIB]);
    assert_eq!(held.as_ptr(), address);
    std::thread::scope(|scope| {
        scope.spawn(check);
    });
    drop(held);
    reset();
}

const ROTATIONS: &[&[usize]] = &[
    &[MIB, MIB / 2],
    &[MIB, MIB / 4],
    &[MIB / 2, 64 << 10],
    &[MIB, MIB / 2, MIB / 4],
];

fn check_alternating(held: usize, writes: usize, sizes: &[usize]) {
    let page = forge_allocator_os::platform().unwrap().page_size;
    let mut buffers = Vec::with_capacity(held + writes);
    reset();
    // Keep the groups untouched. Alternating sizes bypass the repeated-size
    // refill, so individual mappings could otherwise bridge adjacent groups.
    buffers.resize_with(held, || Vec::<u8>::with_capacity(sizes[0]));
    let before = rss();
    for &size in sizes.iter().cycle().take(writes) {
        let mut buffer = Vec::with_capacity(size);
        buffer.extend_from_slice(&[42u8; 200]);
        buffers.push(buffer);
    }
    let used = rss().saturating_sub(before);
    // Allow a 16 KiB transparent huge page per write plus metadata.
    assert!(
        used < writes * (page.max(16 << 10) + (16 << 10)),
        "{writes} writes rotating {sizes:?} after {held} buffers added {used} bytes"
    );
    drop(black_box(buffers));
    reset();
}

#[test]
fn alternating_large_buffers_stay_sparse_between_groups() {
    let _alone = ALONE.lock().unwrap();
    for sizes in ROTATIONS {
        check_alternating(200, 400, sizes);
    }
}

fn map_count() -> usize {
    use std::io::{BufRead, BufReader};
    // Avoid adding a large spare between samples.
    let file = std::fs::File::open("/proc/self/maps").unwrap();
    BufReader::new(file).lines().map(Result::unwrap).count()
}

// The second and third allocations share one live group.
fn hold_group() -> [Vec<u8>; 3] {
    reset();
    std::array::from_fn(|_| Vec::with_capacity(MIB))
}

#[test]
fn mixed_sizes_can_merge_while_a_group_is_live() {
    let _alone = ALONE.lock().unwrap();
    for sizes in [[48 << 10, 64 << 10], [64 << 10, 3 * MIB / 2]] {
        let mut buffers = Vec::with_capacity(4096);
        let held = hold_group();
        let before = map_count();
        for size in sizes.into_iter().cycle().take(4096) {
            buffers.push(Vec::<u8>::with_capacity(size));
        }
        let added = map_count().saturating_sub(before);
        assert!(
            added < 512,
            "4,096 buffers rotating {sizes:?} added {added} VMAs"
        );
        drop(black_box((held, buffers)));
        reset();
    }
}

#[test]
#[ignore = "needs THP=always and 256 MiB of available anonymous huge pages"]
fn growing_vec_keeps_huge_pages() {
    let _alone = ALONE.lock().unwrap();
    let thp = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled");
    if !thp.is_ok_and(|mode| mode.contains("[always]")) {
        return;
    }
    let held = hold_group();
    let huge = || proc_bytes("/proc/self/smaps_rollup", "AnonHugePages:");
    // The second vector reaches 64 KiB at the refill threshold and
    // inherits the group's huge-page policy on remap.
    const SIZE: usize = 64 << 10;
    const REFILL_AT: usize = 16 * MIB / SIZE;
    let prefix: [Vec<u8>; REFILL_AT - 2] = std::array::from_fn(|_| Vec::with_capacity(SIZE));
    for round in 1..=2 {
        let before = huge();
        let mut buffer = Vec::new();
        while buffer.len() < 256 * MIB {
            buffer.extend_from_slice(&[7u8; 4096]);
        }
        let used = huge().saturating_sub(before);
        assert!(
            used >= 128 * MIB,
            "256 MiB Vec {round} added {used} huge-page bytes"
        );
        drop(black_box(buffer));
    }
    drop(black_box((prefix, held)));
    reset();
}

fn check_maps(count: usize, size: usize) {
    let maps = map_count();
    // Allow 4,096 VMAs beyond the 8,192 separated groups for batches,
    // metadata and the rest of this process, well short of 65,530.
    assert!(
        maps < 12_288,
        "{count} buffers of {size} bytes used {maps} VMAs"
    );
}

// Separated groups follow the kernel's policy for 16 KiB faults. Batches
// past the limit explicitly disable THP and must keep the base-page bound.
fn separated_page_size(page: usize) -> usize {
    let read = |file: &str| {
        std::fs::read_to_string(format!("/sys/kernel/mm/transparent_hugepage/{file}"))
            .unwrap_or_default()
    };
    let mode = read("hugepages-16kB/enabled");
    if mode.contains("[always]")
        || (mode.contains("[inherit]") && read("enabled").contains("[always]"))
    {
        page.max(16 << 10)
    } else {
        page
    }
}

#[test]
#[ignore = "reserves up to 19 GiB of address space and needs substantial radix metadata"]
fn sparse_writes_past_the_group_limit() {
    let _alone = ALONE.lock().unwrap();
    let page = forge_allocator_os::platform().unwrap().page_size;
    for sizes in ROTATIONS {
        // 18 GiB of live buffers exceeds the 16 GiB separated-group limit.
        check_alternating(18_432 * MIB / sizes[0], 1_000, sizes);
    }
    for (size, count, writes, half) in [
        (64 << 10, 0, 8_000, false),
        (MIB, 18_432, 1_000, false),
        (64 << 10, 266_240, 8_000, false),
        (MIB, 16_385, 1_000, true),
    ] {
        let mut buffers = Vec::with_capacity(count + writes);
        reset();
        buffers.resize_with(count, || Vec::<u8>::with_capacity(size));
        if half {
            // Drop the first individual buffer and one half of each pair.
            // Collect the spares so all 8,192 slots have one live piece.
            let mut keep = true;
            buffers.retain(|_| {
                keep = !keep;
                keep
            });
            assert_eq!(buffers.len(), 8_192);
            reset();
        }
        check_maps(buffers.len(), size);
        let before = rss();
        for _ in 0..writes {
            let mut buffer = Vec::with_capacity(size);
            buffer.extend_from_slice(&[42u8; 200]);
            buffers.push(buffer);
        }
        let used = rss().saturating_sub(before);
        let fault_size = if count == 0 {
            separated_page_size(page)
        } else {
            page
        };
        assert!(
            used < 50 * MIB + writes * fault_size.saturating_sub(4096),
            "{writes} sparse writes after {count} buffers of {size} bytes added {used} bytes"
        );
        check_maps(buffers.len(), size);
        drop(black_box(buffers));
        reset();
    }
}

#[test]
#[ignore = "reserves 137 GiB of address space and needs several hundred MiB of radix metadata"]
fn live_large_buffers_bound_vma_growth() {
    let _alone = ALONE.lock().unwrap();
    // Mixed individual mappings must still merge adjacent ranges.
    {
        let mut mixed = Vec::with_capacity(80_000);
        let held = hold_group();
        let before = map_count();
        for i in 0..80_000 {
            let size = if i % 2 == 0 { 48 << 10 } else { 64 << 10 };
            mixed.push(Vec::<u8>::with_capacity(size));
        }
        let added = map_count().saturating_sub(before);
        assert!(added < 512, "80,000 mixed buffers added {added} VMAs");
        drop(black_box((held, mixed)));
    }
    // Without a cap, 70,000 separated groups exceed a 65,530-map limit.
    // Keep payloads untouched so this measures placement, not page faults.
    let mut buffers = Vec::with_capacity(140_000);
    for _ in 0..2 {
        reset();
        for count in [16_385, 40_000, 140_000] {
            buffers.resize_with(count, || Vec::<u8>::with_capacity(MIB));
            black_box(&buffers);
            check_maps(count, MIB);
        }
        buffers.clear();
    }
    reset();
}
