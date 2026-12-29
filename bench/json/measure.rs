mod model;
use std::hint::black_box;

#[cfg(feature = "count")]
mod counter {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

    struct Counts;
    #[global_allocator]
    static ALLOCATOR: Counts = Counts;
    static ALLOC: AtomicUsize = AtomicUsize::new(0);
    static REALLOC: AtomicUsize = AtomicUsize::new(0);
    static LIVE: AtomicIsize = AtomicIsize::new(0);

    fn record(p: *mut u8, size: usize) -> *mut u8 {
        if !p.is_null() {
            ALLOC.fetch_add(1, Relaxed);
            LIVE.fetch_add(size as isize, Relaxed);
        }
        p
    }

    // SAFETY: every method forwards the caller's original arguments to System.
    // Atomic increments require no allocation.
    unsafe impl GlobalAlloc for Counts {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            record(unsafe { System.alloc(layout) }, layout.size())
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            record(unsafe { System.alloc_zeroed(layout) }, layout.size())
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            let p = unsafe { System.realloc(ptr, layout, size) };
            if !p.is_null() {
                REALLOC.fetch_add(1, Relaxed);
                LIVE.fetch_add(size as isize - layout.size() as isize, Relaxed);
            }
            p
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            LIVE.fetch_sub(layout.size() as isize, Relaxed);
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    pub fn counts() -> (usize, usize, isize) {
        (
            ALLOC.load(Relaxed),
            REALLOC.load(Relaxed),
            LIVE.load(Relaxed),
        )
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let input = std::fs::read(&args[1]).unwrap();
    let expected = std::fs::read(&args[2]).unwrap();
    let mode = &args[3];
    let rounds = args[4].parse::<usize>().unwrap();
    let text = std::str::from_utf8(&input).unwrap();
    let mut work = input.clone();
    for trial in 0..=rounds {
        #[cfg(feature = "simd")]
        work.copy_from_slice(&input);
        #[cfg(feature = "count")]
        let start = counter::counts();
        #[cfg(not(feature = "count"))]
        let start = std::time::Instant::now();
        let rows = black_box(model::decode(black_box(&mut work), mode, text));
        #[cfg(feature = "count")]
        let parsed = counter::counts();
        #[cfg(not(feature = "count"))]
        let parsed = std::time::Instant::now();
        let out = black_box(model::encode(black_box(&rows)));
        #[cfg(feature = "count")]
        let done = counter::counts();
        #[cfg(not(feature = "count"))]
        let done = std::time::Instant::now();
        assert_eq!(rows.len(), 137019);
        assert!(out == expected, "encoded bytes differ from the reference");
        #[cfg(feature = "count")]
        println!(
            "{trial},{},{},{},{},{},{}",
            parsed.0 - start.0,
            parsed.1 - start.1,
            done.0 - parsed.0,
            done.1 - parsed.1,
            parsed.2 - start.2,
            done.2 - parsed.2
        );
        #[cfg(not(feature = "count"))]
        {
            println!(
                "{trial},{},{}",
                (parsed - start).as_nanos(),
                (done - parsed).as_nanos()
            );
        }
    }
}
