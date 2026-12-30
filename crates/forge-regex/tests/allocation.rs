//! Count only the searching thread. The test runner can allocate on
//! another thread even when this test runs in its own executable.
use forge_regex::Regex;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write;
use std::hint::black_box;

struct Counting;

thread_local! {
    // Const initialization and no destructor keep counter access allocation-free.
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: Counting = Counting;

// SAFETY: all allocations and deallocations use System with unchanged
// pointers and layouts. Counting touches only a thread-local integer.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.with(|count| count.set(count.get().wrapping_add(1)));
        // SAFETY: the caller provided a valid layout.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: alloc delegated this exact allocation to System.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn no_search_allocations_even_on_cold_caches_and_vm_fallback() {
    let mut history = String::new();
    for i in 0..256 {
        write!(history, "{i:08b}").unwrap();
    }
    for (pattern, text) in [
        ("needle", "a needle"),
        ("word|another|example", "example"),
        (r"\b([a-z]+|\w+\d+)\b", "éβ42"),
        ("(a|aa)+b", "aaaaaaaaaab"),
        (r"(?m)^(?:foo|ba[rz])\s+(\d+)$", "xxx\nbar 12\n"),
        (r"\d{4}-\d\d-\d\d", "2024-02-29"),
        ("(?:[01]*1[01]{12})$", history.as_str()),
        ("(a?)*", ""),
    ] {
        let re = Regex::new(pattern).unwrap();
        let before = CALLS.get();
        for _ in 0..50 {
            black_box(re.is_match(black_box(text)));
            black_box(re.find(black_box(text)));
        }
        let after = CALLS.get();
        assert_eq!(before, after, "{pattern}");
    }
}
