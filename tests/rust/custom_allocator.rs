// The Windows process-heap fast path is only valid for the default allocator.
use std::alloc::{alloc_zeroed, dealloc, realloc, GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

struct Counting;
static SEEN: AtomicU32 = AtomicU32::new(0);

#[global_allocator]
static ALLOCATOR: Counting = Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() == 73 { SEEN.fetch_or(1, Relaxed); }
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if layout.size() == 73 && size == 117 { SEEN.fetch_or(2, Relaxed); }
        unsafe { System.realloc(p, layout, size) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        if layout.size() == 117 { SEEN.fetch_or(4, Relaxed); }
        unsafe { System.dealloc(p, layout) }
    }
}

fn main() {
    unsafe {
        let layout = Layout::from_size_align(73, 16).unwrap();
        let p = std::hint::black_box(alloc_zeroed(layout));
        assert!(!p.is_null());
        assert_eq!(p.read_volatile(), 0);
        p.write_volatile(42);
        let p = std::hint::black_box(realloc(p, layout, 117));
        assert!(!p.is_null());
        assert_eq!(p.read_volatile(), 42);
        dealloc(p, Layout::from_size_align(117, 16).unwrap());
    }
    assert_eq!(SEEN.load(Relaxed), 7);
    println!("custom allocator matched");
}
