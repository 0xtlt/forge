//! The size class table against a search through it.

use forge_allocator_core::classes::{FIRST_MEDIUM_CLASS, MEDIUM_PAGE, SMALL_PAGE};
use forge_allocator_core::{
    CANARY_BYTES, CLASS_COUNT, LAYOUT_ID, LAYOUT_ID_FAST, LAYOUT_ID_HARDENED, SMALL_ALIGN_MAX,
    SMALL_MAX, class_page_bytes, class_stride, size_class, usable_stride,
};

/// Reference table: capacities, step and page size of each range.
const RANGES: [(std::ops::RangeInclusive<usize>, usize, usize); 9] = [
    (8..=128, 8, 64 << 10),
    (144..=256, 16, 64 << 10),
    (288..=512, 32, 64 << 10),
    (576..=1024, 64, 64 << 10),
    (1152..=2048, 128, 64 << 10),
    (2304..=4096, 256, 64 << 10),
    (4608..=8192, 512, 256 << 10),
    (9216..=16384, 1024, 256 << 10),
    (18432..=32768, 2048, 256 << 10),
];

fn table() -> Vec<(usize, usize)> {
    RANGES
        .iter()
        .flat_map(|(range, step, page)| range.clone().step_by(*step).map(|size| (size, *page)))
        .collect()
}

#[test]
fn table_matches_expected_ranges() {
    let table = table();
    assert_eq!(table.len(), CLASS_COUNT);
    for (class, (stride, page)) in table.into_iter().enumerate() {
        assert_eq!(class_stride(class), stride, "class {class}");
        assert_eq!(class_page_bytes(class), page, "class {class}");
        assert_eq!(page == MEDIUM_PAGE, class >= FIRST_MEDIUM_CLASS);
    }
    assert_eq!(SMALL_PAGE, 64 << 10);
}

#[test]
fn every_size_and_alignment_matches_a_linear_search() {
    let strides: Vec<usize> = table().into_iter().map(|(stride, _)| stride).collect();
    let mut pairs = 0;
    for shift in 0..=16 {
        let align = 1 << shift;
        for size in 1..=65536 {
            let expected = if align > SMALL_ALIGN_MAX || size + CANARY_BYTES > SMALL_MAX {
                None
            } else {
                strides
                    .iter()
                    .position(|stride| usable_stride(*stride) >= size && stride % align == 0)
            };
            assert_eq!(
                size_class(size, align),
                expected,
                "size {size}, align {align}"
            );
            pairs += 1;
        }
    }
    assert_eq!(pairs, 1_114_112);
}

#[test]
fn sizes_outside_of_the_table_have_no_class() {
    for shift in 0..64 {
        let align = 1 << shift;
        assert_eq!(size_class(0, align), None);
        for back in 0..8192 {
            assert_eq!(size_class(usize::MAX - back, align), None);
        }
        assert_eq!(size_class(isize::MAX as usize, align), None);
    }
}

#[test]
fn layout_id_is_frozen() {
    // A new value means a new ABI version: old generated code must not link any more.
    assert_eq!(LAYOUT_ID_FAST, 0x668f_1178_dd67_1b4e);
    assert_eq!(LAYOUT_ID_HARDENED, 0x7ba6_2d5d_a4be_0607);
    assert_ne!(LAYOUT_ID_FAST, LAYOUT_ID_HARDENED);
    #[cfg(not(feature = "hardened"))]
    assert_eq!(LAYOUT_ID, LAYOUT_ID_FAST);
    #[cfg(feature = "hardened")]
    assert_eq!(LAYOUT_ID, LAYOUT_ID_HARDENED);
}
