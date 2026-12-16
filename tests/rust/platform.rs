// Platform ABI surface: thread-locals (TLV descriptors on Mach-O, TLS
// descriptors on ELF), atomics, C-variadic calls (stack on Apple arm64,
// registers under AAPCS64), C callbacks and statics reached through the GOT.

use std::cell::{Cell, RefCell};
use std::ffi::{c_char, c_double, c_int, c_long, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU16, AtomicU64, AtomicUsize, Ordering::*};

// The UCRT implements snprintf inline for C callers. Its compatibility
// archive supplies the external function used by this Rust declaration.
#[cfg_attr(target_env = "msvc", link(name = "legacy_stdio_definitions", kind = "static", modifiers = "-bundle"))]
unsafe extern "C" {
    fn snprintf(buf: *mut c_char, n: usize, fmt: *const c_char, ...) -> c_int;
}

unsafe extern "C" {
    fn qsort(base: *mut c_void, n: usize, size: usize, cmp: extern "C" fn(*const c_void, *const c_void) -> c_int);
    fn strtol(s: *const c_char, end: *mut *mut c_char, base: c_int) -> c_long;
}

thread_local! {
    static COUNTER: Cell<u64> = const { Cell::new(7) };
    static NAMES: RefCell<Vec<String>> = RefCell::new(Vec::new());
    static BIG: RefCell<[u32; 64]> = const { RefCell::new([3; 64]) };
}

static TOTAL: AtomicU64 = AtomicU64::new(0);
pub static EXPORTED: AtomicUsize = AtomicUsize::new(40);
static mut TABLE: [i32; 8] = [5, -3, 9, 0, 12, -7, 1, 4];

#[inline(never)]
fn bump(by: u64) -> u64 {
    COUNTER.with(|c| {
        c.set(c.get() + by);
        c.get()
    })
}

extern "C" fn cmp_i32(a: *const c_void, b: *const c_void) -> c_int {
    let (a, b) = unsafe { (*(a as *const i32), *(b as *const i32)) };
    a.cmp(&b) as c_int
}

fn fmt_c(fmt: &str, f: impl Fn(*mut c_char, usize, *const c_char) -> c_int) -> String {
    let mut buf = [0u8; 256];
    let cfmt = format!("{fmt}\0");
    let n = f(buf.as_mut_ptr() as *mut c_char, buf.len(), cfmt.as_ptr() as *const c_char);
    String::from_utf8_lossy(&buf[..n as usize]).into_owned()
}

fn atomics() {
    let a = AtomicI32::new(10);
    println!("add {} sub {} and {} or {} xor {}", a.fetch_add(5, SeqCst), a.fetch_sub(3, SeqCst), a.fetch_and(0b1110, SeqCst),
        a.fetch_or(0b0001, SeqCst), a.fetch_xor(0xff, SeqCst));
    println!("max {} min {} nand {} swap {} now {}", a.fetch_max(1000, SeqCst), a.fetch_min(-4, SeqCst), a.fetch_nand(6, SeqCst),
        a.swap(77, AcqRel), a.load(Acquire));
    println!("cas {:?} {:?} {:?}", a.compare_exchange(77, 78, SeqCst, SeqCst), a.compare_exchange(77, 79, AcqRel, Relaxed),
        a.compare_exchange_weak(78, 80, Release, Relaxed).is_ok() || a.load(Relaxed) == 78);
    let b = AtomicU8::new(250);
    let w = AtomicU16::new(65530);
    println!("u8 {} {} u16 {} {}", b.fetch_add(10, Relaxed), b.load(Relaxed), w.fetch_add(10, Relaxed), w.load(Relaxed));
    println!("umax {} umin {} {}", b.fetch_max(200, SeqCst), b.fetch_min(9, SeqCst), b.load(SeqCst));
    // The reference-count overflow check uses the sign of the old word.
    // Check both signed overflow and unsigned wrap in the locked increment.
    for initial in 0..=u8::MAX {
        let count = AtomicU8::new(std::hint::black_box(initial));
        assert_eq!(count.fetch_add(1, Relaxed) > i8::MAX as u8, initial > 127);
        assert_eq!(count.fetch_sub(1, Release) == 1, initial == 0);
        assert_eq!(count.load(Acquire), initial);
    }
    // The subtraction must still precede an intervening access to the word.
    w.store(1, Relaxed);
    let old = w.fetch_sub(1, Relaxed);
    let observed = w.load(Relaxed);
    assert_eq!(old == 1, observed == 0);
    w.fetch_or(0x8100, Relaxed);
    w.fetch_xor(0x0100, AcqRel);
    assert_eq!(w.load(Relaxed), (observed | 0x8100) ^ 0x0100);
    let flag = AtomicBool::new(false);
    println!("flag {} {} {}", flag.swap(true, SeqCst), flag.fetch_and(false, SeqCst), flag.load(SeqCst));
}

fn allocator_layouts() {
    use std::alloc::{alloc, alloc_zeroed, dealloc, realloc, Layout};

    for align in std::hint::black_box([1, 8, 16, 32, 64, 4096]) {
        for zeroed in [false, true] {
            let mut layout = Layout::from_size_align(9, align).unwrap();
            unsafe {
                let mut p = if zeroed { alloc_zeroed(layout) } else { alloc(layout) };
                assert!(!p.is_null() && p.addr() % align == 0);
                if zeroed { assert!(std::slice::from_raw_parts(p, layout.size()).iter().all(|&b| b == 0)); }
                for size in [97, 5] {
                    p.write_bytes(0xa5, layout.size());
                    p = realloc(p, layout, size);
                    assert!(!p.is_null() && p.addr() % align == 0);
                    assert!(std::slice::from_raw_parts(p, layout.size().min(size)).iter().all(|&b| b == 0xa5));
                    layout = Layout::from_size_align(size, align).unwrap();
                }
                dealloc(p, layout);
            }
        }
    }
}

fn main() {
    allocator_layouts();
    #[cfg(all(windows, target_arch = "x86_64", target_env = "gnu"))]
    {
        // Keep the std archive members for both native libraries reachable.
        std::hint::black_box(std::env::home_dir());
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let _client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        listener.accept().unwrap();
    }
    // Thread-locals: each thread sees its own copy, initialized from the image.
    println!("main tls {} {}", bump(1), bump(10));
    let shared = Arc::new(AtomicU64::new(0));
    let handles: Vec<_> = (0..4u64)
        .map(|t| {
            let shared = shared.clone();
            std::thread::spawn(move || {
                let mut last = 0;
                for i in 0..1000 {
                    last = bump(t + 1);
                    shared.fetch_add(i, Relaxed);
                    TOTAL.fetch_add(1, SeqCst);
                }
                NAMES.with(|n| n.borrow_mut().push(format!("thread{t}")));
                BIG.with(|b| b.borrow_mut()[t as usize] += t as u32);
                let big: u32 = BIG.with(|b| b.borrow().iter().sum());
                (last, NAMES.with(|n| n.borrow().join(",")), big)
            })
        })
        .collect();
    for h in handles {
        println!("{:?}", h.join().unwrap());
    }
    println!("main tls after {} names {} total {} shared {}", bump(0), NAMES.with(|n| n.borrow().len()), TOTAL.load(SeqCst),
        shared.load(SeqCst));

    atomics();

    // C-variadic calls: integers, doubles and pointers mixed, more than 8 of each.
    let s = fmt_c("%d %ld %s %.3f %c %lld %u", |b, n, f| unsafe {
        snprintf(b, n, f, -5 as c_int, 123456789 as c_long, b"str\0".as_ptr() as *const c_char, 2.5 as c_double, b'x' as c_int, -9i64, 4000000000u32)
    });
    println!("{s}");
    let s = fmt_c("%d %d %d %d %d %d %d %d %d %d %d", |b, n, f| unsafe {
        snprintf(b, n, f, 1 as c_int, 2 as c_int, 3 as c_int, 4 as c_int, 5 as c_int, 6 as c_int, 7 as c_int, 8 as c_int, 9 as c_int,
            10 as c_int, 11 as c_int)
    });
    println!("{s}");
    let s = fmt_c("%.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %d %.2f", |b, n, f| unsafe {
        snprintf(b, n, f, 1.5f64, 2.5f64, 3.5f64, 4.5f64, 5.5f64, 6.5f64, 7.5f64, 8.5f64, 9.5f64, 10.5f64, 42 as c_int, 0.25f64)
    });
    println!("{s}");

    // C callback and a mutable static.
    let table = &raw mut TABLE;
    unsafe {
        qsort(table as *mut c_void, 8, 4, cmp_i32);
        println!("{:?}", *table);
        println!("{}", strtol(b"-12345xyz\0".as_ptr() as *const c_char, std::ptr::null_mut(), 10));
    }
    println!("exported {}", EXPORTED.fetch_add(2, SeqCst) + 2);
}
