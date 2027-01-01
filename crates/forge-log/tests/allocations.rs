//! Count only the logging thread. The test runner can allocate concurrently.
use forge_log::{Format, Level, Logger, Value};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering};

thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: Counting = Counting;
struct Counting;

// SAFETY: All pointers and layouts are forwarded unchanged to System.
// The counter needs neither allocation nor a thread-local destructor.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CALLS.set(CALLS.get().wrapping_add(1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

struct Counter;
static BYTES: AtomicUsize = AtomicUsize::new(0);

impl Write for Counter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        BYTES.fetch_add(data.len(), Ordering::Relaxed);
        Ok(data.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn short_records_use_the_stack_and_long_records_reuse_storage() {
    let logger = Logger::builder()
        .filter("info")
        .writer(Counter)
        .build()
        .unwrap();
    let text = "a".repeat(4096);
    let write = |n| {
        logger
            .log(Level::Info, "t", format_args!("{}", &text[..n]), &[])
            .unwrap();
    };
    let before = CALLS.get();
    // Text adds "INFO t: " and a newline. A timestamp can add up to 31 bytes.
    let len = if cfg!(feature = "time") { 984 } else { 1015 };
    write(len);
    assert_eq!(before, CALLS.get());
    let bytes = BYTES.load(Ordering::Relaxed);
    assert!(bytes <= 1024);
    if !cfg!(feature = "time") {
        assert_eq!(bytes, 1024);
        write(len + 1);
        assert!(CALLS.get() > before);
    }
    write(4096);
    let json = Logger::builder()
        .filter("info")
        .format(Format::Json)
        .writer(Counter)
        .build()
        .unwrap();
    let warm = CALLS.get();
    for _ in 0..100 {
        write(4096);
        json.log(
            Level::Info,
            "t",
            format_args!("small {}", 42),
            &[("value", Value::Display(&42))],
        )
        .unwrap();
    }
    assert_eq!(warm, CALLS.get());
}
