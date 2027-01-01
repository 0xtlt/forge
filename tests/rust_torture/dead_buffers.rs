// Vectors nobody reads, and vectors somebody does: what a caller that only
// wants the length of a result sees must not depend on whether the buffer
// behind it was ever made. Each function is called both ways. With
// `--cfg own_allocator` the program brings its own global allocator and
// checks that every block is freed once; how many there were is the
// compiler's own business, and only printed with `ALLOCS=1` in the
// environment.

include!("common.rs");

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counting;
static MADE: AtomicUsize = AtomicUsize::new(0);
static FREED: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        MADE.fetch_add(1, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        FREED.fetch_add(1, Relaxed);
        unsafe { System.dealloc(p, l) }
    }
}

#[cfg_attr(own_allocator, global_allocator)]
#[allow(dead_code)]
static GLOBAL: Counting = Counting;

/// The allocations `f` makes; all of them are freed again.
fn allocations(name: &str, f: impl FnOnce()) {
    let (made, freed) = (MADE.load(Relaxed), FREED.load(Relaxed));
    f();
    let (made, freed) = (MADE.load(Relaxed) - made, FREED.load(Relaxed) - freed);
    assert_eq!(made, freed, "{name}: leaked or freed twice");
    if std::env::var_os("ALLOCS").is_some() {
        println!("allocs {name} {made}");
    }
}

// ---------------------------------------------------------------- unread

/// The way from `at` up to the root, root first.
#[inline(never)]
fn path(parent: &[usize], mut at: usize) -> Vec<usize> {
    let mut v = Vec::new();
    while at != usize::MAX {
        v.push(at);
        at = parent[at];
    }
    v.reverse();
    v
}

#[inline(never)]
fn lengths(parent: &[usize], rounds: usize) -> usize {
    let mut n = 0;
    for k in 0..rounds {
        n += path(parent, k % parent.len()).len();
    }
    n
}

#[inline(never)]
fn is_empty(parent: &[usize], at: usize) -> bool {
    path(parent, at).is_empty()
}

/// A buffer that never leaves the function.
#[inline(never)]
fn local(n: usize) -> usize {
    let mut v = Vec::new();
    for i in 0..n {
        if i % 3 != 0 {
            v.push(i as u32);
        }
    }
    v.reverse();
    v.len()
}

/// Two results, one of which is read.
#[inline(never)]
fn both(n: usize) -> (Vec<u16>, Vec<u64>) {
    let (mut a, mut b) = (Vec::new(), Vec::with_capacity(4));
    for i in 0..n {
        a.push(i as u16);
        if i % 2 == 0 {
            b.push(i as u64 * 3);
        }
    }
    (a, b)
}

#[inline(never)]
fn both_lengths(n: usize) -> usize {
    let (a, b) = both(n);
    a.len() * 1000 + b.len()
}

#[inline(never)]
fn one_length(n: usize) -> usize {
    let (a, b) = both(n);
    a.len() + b.iter().sum::<u64>() as usize
}

fn unread(s: &mut Hash) {
    let parent: Vec<usize> = (0..200usize).map(|i| if i == 0 { usize::MAX } else { (i - 1) / 2 }).collect();
    let parent = black_box(parent);
    let line: Vec<usize> = (0..200usize).map(|i| i.wrapping_sub(1)).collect();
    let line = black_box(line);
    println!("{:?}", path(&parent, 150));
    println!("{:?}", path(&line, 9));
    allocations("lengths", || s.add(lengths(&parent, 1000) as u128));
    allocations("lengths(line)", || s.add(lengths(&line, 400) as u128));
    allocations("is_empty", || s.add(is_empty(&parent, 7) as u128 + 2 * is_empty(&parent, usize::MAX) as u128));
    allocations("local", || s.add(local(black_box(100)) as u128));
    allocations("both_lengths", || s.add(both_lengths(black_box(33)) as u128));
    allocations("one_length", || s.add(one_length(black_box(33)) as u128));
    let (a, b) = both(black_box(9));
    println!("{a:?} {b:?}");
}

// -------------------------------------------------------- somebody looks

#[inline(never)]
fn last_of(parent: &[usize], at: usize) -> usize {
    let v = path(parent, at);
    v.len() + v[v.len() - 1] + v[0]
}

#[inline(never)]
fn room_of(parent: &[usize], at: usize) -> (usize, usize) {
    let v = path(parent, at);
    (v.len(), v.capacity())
}

#[inline(never)]
fn opaque(v: Vec<usize>) -> usize {
    black_box(&v).iter().fold(7, |h, &x| h * 31 + x)
}

#[inline(never)]
fn handed_on(parent: &[usize], at: usize) -> usize {
    let v = path(parent, at);
    let n = v.len();
    n + opaque(v)
}

thread_local! {
    static KEPT: Cell<Option<Vec<usize>>> = const { Cell::new(None) };
}

#[inline(never)]
fn kept(parent: &[usize], at: usize) -> usize {
    let v = path(parent, at);
    let n = v.len();
    KEPT.set(Some(v));
    n
}

#[inline(never)]
fn address(parent: &[usize], at: usize) -> bool {
    let v = path(parent, at);
    v.as_ptr().is_aligned() && black_box(v.as_ptr()) != black_box(8 as *const usize) && v.len() > 3
}

static DROPS: AtomicUsize = AtomicUsize::new(0);

struct Noisy(usize);
impl Drop for Noisy {
    fn drop(&mut self) {
        DROPS.store(DROPS.load(Relaxed) * 3 + self.0, Relaxed);
    }
}

#[inline(never)]
fn noisy(n: usize) -> Vec<Noisy> {
    let mut v = Vec::new();
    for i in 0..n {
        v.push(Noisy(i));
    }
    v
}

#[inline(never)]
fn noisy_len(n: usize) -> usize {
    noisy(n).len()
}

#[inline(never)]
fn strings(n: usize) -> Vec<String> {
    (0..n).map(|i| "x".repeat(i)).collect()
}

#[inline(never)]
fn strings_len(n: usize) -> usize {
    strings(n).len()
}

/// The sum depends on what was written: a read through an iterator.
#[inline(never)]
fn read_back(n: usize) -> usize {
    let mut v = Vec::new();
    for i in 0..n {
        v.push(i * 7);
        if i % 5 == 4 {
            let k = v.len() / 2;
            v.swap(0, k);
        }
    }
    if v.first().copied().unwrap_or(3) > 20 { v.len() } else { 0 }
}

fn looked_at(s: &mut Hash) {
    let parent: Vec<usize> = (0..100usize).map(|i| if i == 0 { usize::MAX } else { i / 3 }).collect();
    let parent = black_box(parent);
    for at in [0, 1, 50, 99] {
        s.add(last_of(&parent, at) as u128);
        let (len, cap) = room_of(&parent, at);
        println!("len {len} cap {cap}");
        s.add(handed_on(&parent, at) as u128);
        s.add(kept(&parent, at) as u128);
        println!("{:?}", KEPT.take());
        s.add(address(&parent, at) as u128);
    }
    for n in [0, 1, 5, 12] {
        s.add(noisy_len(black_box(n)) as u128);
        println!("drops {}", DROPS.load(Relaxed));
        allocations("strings", || s.add(strings_len(black_box(n)) as u128));
        s.add(read_back(black_box(n * 4)) as u128);
    }
}

// ---------------------------------------------------------------- panics

#[inline(never)]
fn until(parent: &[usize], mut at: usize, stop: usize) -> Vec<usize> {
    let mut v = Vec::new();
    while at != usize::MAX {
        assert!(at != stop, "stopped at {at} after {}", v.len());
        v.push(at);
        at = parent[at];
    }
    v.reverse();
    v
}

#[inline(never)]
fn until_len(parent: &[usize], at: usize, stop: usize) -> usize {
    until(parent, at, stop).len()
}

/// More than `isize::MAX` bytes: the length of the buffer is checked.
#[inline(never)]
fn too_many(n: usize) -> usize {
    let mut v: Vec<u64> = Vec::with_capacity(n);
    v.push(1);
    v.len()
}

#[inline(never)]
fn reserved(n: usize) -> Result<usize, bool> {
    let mut v: Vec<u64> = Vec::new();
    match v.try_reserve(n) {
        Ok(()) => {
            v.push(1);
            Ok(v.len())
        }
        Err(e) => Err(format!("{e}").is_empty()),
    }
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

fn panics(s: &mut Hash) {
    // No address space holds the last but one: the error is the program's.
    for n in [1usize, 100, 1 << (usize::BITS - 5), 1 << (usize::BITS - 3)] {
        println!("{:?}", reserved(black_box(n)));
    }
    s.add(1);
    if cfg!(panic = "abort") {
        // wasm32-wasip1: a panic aborts, nothing to catch.
        println!("unwind skip");
        return;
    }
    let parent: Vec<usize> = (0..60usize).map(|i| i.wrapping_sub(1)).collect();
    let mut broken = parent.clone();
    broken[20] = 1 << 30;
    let (parent, broken) = (black_box(parent), black_box(broken));
    for stop in [0, 13, 59, 60] {
        allocations("until", || {
            let r = catch_unwind(AssertUnwindSafe(|| until_len(&parent, 59, black_box(stop))));
            println!("{}", message(r));
        });
    }
    println!("{}", message(catch_unwind(AssertUnwindSafe(|| until_len(&broken, 40, 99)))));
    println!("{}", message(catch_unwind(AssertUnwindSafe(|| lengths(&broken, 41)))));
    for n in [1usize, 100, 1 << (usize::BITS - 3), usize::MAX] {
        println!("{}", message(catch_unwind(AssertUnwindSafe(|| too_many(black_box(n))))));
    }
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    unread(&mut Hash::new("unread"));
    looked_at(&mut Hash::new("looked_at"));
    panics(&mut Hash::new("panics"));
}
