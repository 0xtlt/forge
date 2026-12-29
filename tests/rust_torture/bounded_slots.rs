// Buffers of a size only known at run time, on both sides of the size up to
// which one may live on the stack: the same contents and the same panics, and
// a pointer that the allocator did not make never gets to it (`free` of the
// system aborts). With `--cfg own_allocator` the program brings an allocator
// that checks this itself, and that every block is freed once; `ALLOCS=1` in
// the environment then prints how many there were.

include!("common.rs");

use std::alloc::{GlobalAlloc, Layout, System, alloc, alloc_zeroed, dealloc, handle_alloc_error};
use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// Puts the size in front of each block, and looks for it when it is freed.
struct Checking;
static MADE: AtomicUsize = AtomicUsize::new(0);
static FREED: AtomicUsize = AtomicUsize::new(0);
const MARK: usize = 0x5eed_b10c_c0de_f00d_u64 as usize;

fn padded(l: Layout) -> (Layout, usize) {
    let front = l.align().max(16);
    (Layout::from_size_align(l.size() + front, front).unwrap(), front)
}

unsafe impl GlobalAlloc for Checking {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        MADE.fetch_add(1, Relaxed);
        let (full, front) = padded(l);
        unsafe {
            let p = System.alloc(full);
            if p.is_null() {
                return p;
            }
            // Not zeros by accident.
            p.write_bytes(0xa5, full.size());
            p.cast::<usize>().write(l.size() ^ MARK);
            p.add(front)
        }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        FREED.fetch_add(1, Relaxed);
        let (full, front) = padded(l);
        unsafe {
            let p = p.sub(front);
            if p.cast::<usize>().read() != l.size() ^ MARK {
                println!("freed a block that was not made: {} bytes", l.size());
                std::process::exit(3);
            }
            p.cast::<usize>().write(0);
            System.dealloc(p, full)
        }
    }
}

#[cfg_attr(own_allocator, global_allocator)]
#[allow(dead_code)]
static GLOBAL: Checking = Checking;

fn balanced<R>(name: &str, n: usize, f: impl FnOnce() -> R) -> R {
    let (made, freed) = (MADE.load(Relaxed), FREED.load(Relaxed));
    let r = f();
    let (made, freed) = (MADE.load(Relaxed) - made, FREED.load(Relaxed) - freed);
    assert_eq!(made, freed, "{name}({n}): leaked or freed twice");
    if std::env::var_os("ALLOCS").is_some() {
        println!("allocs {name} {n} {made}");
    }
    r
}

const SIZES: [usize; 12] = [0, 1, 2, 16, 64, 99, 127, 128, 129, 256, 500, 2000];

/// Random writes, then everything is read.
#[inline(never)]
fn marks(n: usize, seed: usize) -> usize {
    let mut v = vec![usize::MAX; n];
    let mut k = seed;
    let mut c = 0;
    while n != 0 && c < 2 * n {
        k = k.wrapping_mul(31).wrapping_add(7) % n;
        if v[k] == usize::MAX {
            v[k] = c;
        }
        c += 1;
    }
    v.iter().fold(n, |s, &x| s.wrapping_mul(33).wrapping_add(x))
}

#[inline(never)]
fn zeroed(n: usize, at: usize) -> u64 {
    let mut v = vec![0u64; n];
    if at < n {
        v[at] = 5;
    }
    v.iter().fold(1, |s, &x| s * 3 % 1_000_003 + x)
}

#[inline(never)]
fn bytes(n: usize) -> usize {
    let mut v = vec![b'-'; n];
    for i in (0..n).step_by(3) {
        v[i] = b'a' + (i % 26) as u8;
    }
    v.iter().fold(0usize, |s, &b| s.wrapping_mul(131).wrapping_add(b as usize))
}

/// Twelve bytes each: the count and the size are not a shift apart.
#[inline(never)]
fn triples(n: usize) -> u32 {
    let mut v = vec![[1u32, 2, 3]; n];
    for (i, t) in v.iter_mut().enumerate() {
        t[i % 3] += i as u32;
    }
    v.iter().map(|t| t[0] ^ t[1].rotate_left(7) ^ t[2].rotate_left(13)).fold(0, |s, x| s.wrapping_mul(17) + x % 1000)
}

/// Two at a time, and one per round of a loop.
#[inline(never)]
fn pair(n: usize, m: usize) -> usize {
    let mut a = vec![1usize; n];
    let mut b = vec![2usize; m];
    for i in 0..n.min(m) {
        a[i] += b[m - 1 - i];
        b[i] += a[n - 1 - i];
    }
    a.iter().chain(&b).fold(0, |s, &x| s.wrapping_mul(7).wrapping_add(x))
}

#[inline(never)]
fn rounds(n: usize) -> usize {
    let mut total = 0usize;
    for r in 0..6 {
        let mut v = vec![r; n * r];
        if let Some(x) = v.last_mut() {
            *x += 1;
        }
        total = v.iter().fold(total, |s, &x| s.wrapping_mul(5).wrapping_add(x));
    }
    total
}

/// The old one is still there when the next one is made.
#[inline(never)]
fn chained(n: usize) -> usize {
    let mut v = vec![1usize; n];
    for r in 0..5 {
        let mut w = vec![r; n + r];
        for i in 0..n {
            w[i] += v[n - 1 - i];
        }
        v = w;
        v.truncate(n);
    }
    v.iter().fold(0, |s, &x| s.wrapping_mul(3).wrapping_add(x))
}

#[inline(never)]
fn escapes(n: usize) -> Vec<usize> {
    let mut v = vec![3usize; n];
    for (i, x) in v.iter_mut().enumerate() {
        *x += i;
    }
    v
}

#[inline(never)]
fn grows(n: usize) -> usize {
    let mut v = vec![4usize; n];
    for i in 0..5 {
        v.push(i);
    }
    v.iter().fold(0, |s, &x| s.wrapping_mul(3).wrapping_add(x))
}

/// Entered again while its buffer is in use.
#[inline(never)]
fn nested(n: usize, depth: usize) -> usize {
    let mut v = vec![depth; n];
    if depth > 0 && n > 0 {
        v[depth % n] = nested(n, depth - 1);
    }
    v.iter().fold(depth, |s, &x| s.wrapping_mul(3).wrapping_add(x))
}

#[repr(align(64))]
#[derive(Clone, Copy)]
struct Wide([u8; 64]);

#[inline(never)]
fn aligned(n: usize) -> usize {
    let mut v = vec![Wide([1; 64]); n];
    for (i, w) in v.iter_mut().enumerate() {
        w.0[i % 64] = i as u8;
    }
    assert!(v.as_ptr() as usize % 64 == 0);
    v.iter().fold(0, |s, w| s * 3 % 1_000_003 + w.0.iter().map(|&b| b as usize).sum::<usize>())
}

/// Size and alignment both unknown.
#[inline(never)]
fn raw(size: usize, align: usize, zero: bool) -> usize {
    let l = Layout::from_size_align(size.max(1), align).unwrap();
    unsafe {
        let p = if zero { alloc_zeroed(l) } else { alloc(l) };
        if p.is_null() {
            handle_alloc_error(l);
        }
        let off = p as usize % align;
        if !zero {
            p.write_bytes(7, l.size());
        }
        p.add(size / 2).write(9);
        let s = (0..l.size()).fold(0usize, |s, i| s.wrapping_mul(3).wrapping_add(p.add(i).read() as usize));
        dealloc(p, l);
        s + off
    }
}

#[inline(never)]
fn checked(i: usize, n: usize) -> usize {
    assert!(i != n, "reached {n}");
    i * 2
}

/// Unwinds with the buffer alive when `stop` is hit.
#[inline(never)]
fn unwinds(n: usize, stop: usize) -> usize {
    let mut v = vec![usize::MAX; n];
    for i in 0..n {
        v[i] = checked(i, stop);
    }
    v.iter().fold(0, |s, &x| s.wrapping_mul(3).wrapping_add(x))
}

/// An index out of bounds with the buffer alive.
#[inline(never)]
fn out_of_bounds(n: usize, at: usize) -> usize {
    let mut v = vec![1usize; n];
    v[at] = 2;
    v.iter().sum()
}

#[inline(never)]
fn sorted(n: usize) -> usize {
    let mut v = vec![0u32; n];
    let mut r = Rng::new(n as u64);
    for x in v.iter_mut() {
        *x = (r.next() % 1000) as u32;
    }
    v.sort_unstable();
    v.iter().fold(0, |s, &x| s.wrapping_mul(31).wrapping_add(x as usize))
}

fn message(r: std::thread::Result<usize>) -> String {
    match r {
        Ok(n) => format!("ok {n}"),
        Err(e) => match (e.downcast_ref::<String>(), e.downcast_ref::<&str>()) {
            (Some(s), _) => s.clone(),
            (_, Some(s)) => s.to_string(),
            _ => "?".into(),
        },
    }
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let mut s = Hash::new("contents");
    for n in SIZES {
        let n = black_box(n);
        println!("{n}: {}", balanced("marks", n, || marks(n, 3)));
        s.add(balanced("zeroed", n, || zeroed(n, n / 2)) as u128);
        s.add(balanced("bytes", n, || bytes(n)) as u128);
        s.add(balanced("bytes", 8 * n, || bytes(8 * n)) as u128);
        s.add(balanced("triples", n, || triples(n)) as u128);
        s.add(balanced("pair", n, || pair(n, black_box(100))) as u128);
        s.add(balanced("rounds", n, || rounds(n)) as u128);
        s.add(balanced("chained", n, || chained(n)) as u128);
        s.add(balanced("escapes", n, || escapes(n).iter().sum::<usize>()) as u128);
        s.add(balanced("grows", n, || grows(n)) as u128);
        s.add(balanced("nested", n, || nested(n, 5)) as u128);
        s.add(balanced("aligned", n, || aligned(n)) as u128);
        s.add(balanced("sorted", n, || sorted(n)) as u128);
    }
    drop(s);
    let mut s = Hash::new("raw");
    for size in [0usize, 1, 100, 1023, 1024, 1025, 5000] {
        for align in [1usize, 8, 16, 32, 4096] {
            for zero in [false, true] {
                s.add(balanced("raw", size, || raw(black_box(size), black_box(align), zero)) as u128);
            }
        }
    }
    drop(s);
    if cfg!(panic = "abort") {
        // wasm32-wasip1: a panic aborts, nothing to catch.
        println!("unwind skip");
        return;
    }
    for n in [1usize, 64, 128, 129, 500] {
        for stop in [0, n - 1, n] {
            balanced("unwinds", n, || {
                let r = catch_unwind(AssertUnwindSafe(|| unwinds(black_box(n), black_box(stop))));
                println!("{n} {stop}: {}", message(r));
            });
        }
        for at in [0, n] {
            balanced("out_of_bounds", n, || {
                let r = catch_unwind(AssertUnwindSafe(|| out_of_bounds(black_box(n), black_box(at))));
                println!("{n} {at}: {}", message(r));
            });
        }
    }
    for n in [1usize << (usize::BITS - 4), 1 << (usize::BITS - 3), usize::MAX] {
        println!("{}", message(catch_unwind(AssertUnwindSafe(|| marks(black_box(n), 1)))));
    }
}
