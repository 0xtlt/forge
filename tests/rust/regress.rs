// Regressions found by building Forge with Forge and by the crate corpus
// (tests/corpus). Output must match LLVM.

use std::hint::black_box;

// `Option<&T>` is `noalias readonly` like `&T` but may be null: its loads
// must not be hoisted above the `Some` test (forge-opt's cse::process_block).
#[inline(never)]
fn sum_with_optional(xs: &[u32], extra: Option<&(u64, u64)>) -> u64 {
    let mut s = 0u64;
    for &x in xs {
        if x & 1 == 1 {
            if let Some(e) = extra {
                s = s.wrapping_add(e.0 ^ e.1);
            }
        }
        s = s.wrapping_add(x as u64);
    }
    s
}

// Reversed iteration with a runtime trip count: the 4x unrolled copies must
// stop at the start of the slice for every length (forge-aarch64's lowering).
#[inline(never)]
fn extend_reversed(out: &mut Vec<[u64; 4]>, xs: &[[u64; 4]]) {
    out.extend(xs.iter().rev());
}

#[inline(never)]
fn count_down(mut i: usize, step: usize, xs: &[u8]) -> u64 {
    let mut h = 0u64;
    while i != 0 {
        i -= step;
        h = h.wrapping_mul(131).wrapping_add(xs[i] as u64);
    }
    h
}

// A static whose initializer points to another allocation: the inner one is
// an anonymous nested static without a type (bstr's and chrono's tables).
#[repr(C)]
struct AlignAs<B: ?Sized, A> {
    _align: [A; 0],
    bytes: B,
}
static ALIGNED: &AlignAs<[u8], u32> = &AlignAs { _align: [], bytes: *b"nested static bytes" };
static TABLE: &[&[u16]] = &[&[1, 2, 3], &[], &[40, 50]];
static mut COUNTERS: &mut [u32] = &mut [5, 6, 7];

// An array repeat of a one-byte element that is not a scalar (harfrust).
#[inline(never)]
fn repeat_union_bytes(k: u8) -> u32 {
    use std::mem::MaybeUninit;
    use std::sync::atomic::{AtomicU8, Ordering};
    let mut cells: [MaybeUninit<AtomicU8>; 24] = [const { MaybeUninit::uninit() }; 24];
    for (i, c) in cells.iter_mut().enumerate() {
        c.write(AtomicU8::new(k.wrapping_mul(i as u8)));
    }
    let filled: [MaybeUninit<AtomicU8>; 9] = [MaybeUninit::new(AtomicU8::new(k)), MaybeUninit::uninit(), MaybeUninit::uninit(), MaybeUninit::uninit(), MaybeUninit::uninit(), MaybeUninit::uninit(), MaybeUninit::uninit(), MaybeUninit::uninit(), MaybeUninit::uninit()];
    let first = unsafe { filled[0].assume_init_ref().load(Ordering::Relaxed) } as u32;
    first + cells.iter().map(|c| unsafe { c.assume_init_ref().load(Ordering::Relaxed) } as u32).sum::<u32>()
}

// Wrapping pointer induction arithmetic can wrap back to `base` modulo 2^N:
// `base + 8 + 2 * ((usize::MAX >> 1) - 3) == base`.
#[inline(never)]
fn wrapping_induction_alias(arr: &mut [u64; 2]) -> u64 {
    let base = arr.as_mut_ptr();
    let mut p = unsafe { base.add(1) };
    let mut sum = 0u64;
    let step = (usize::MAX >> 1) - 3;
    for i in 0..4u32 {
        if i == 2 {
            unsafe { *p = 99; }
        }
        sum += unsafe { *base };
        p = p.wrapping_byte_add(step);
    }
    sum
}

// Bit-by-bit address reconstruction via control flow, comparisons, and table
// lookups captures the pointer parameter (must not be marked `nocapture`).
#[inline(never)]
fn expose_bits(p: *mut u64) -> usize {
    let x = p.expose_provenance();
    let mut out = 0usize;
    for b in 0..usize::BITS {
        if (x & (1usize << b)) != 0 {
            out |= 1usize << b;
        }
    }
    out
}

#[inline(never)]
fn expose_bsearch(p: *mut u64) -> usize {
    let x = p.expose_provenance();
    let mut lo = 0usize;
    let mut hi = usize::MAX;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if x > mid {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

static BIT_TABLE: [usize; 2] = [0, 1];
#[inline(never)]
fn expose_table(p: *mut u64) -> usize {
    let x = p.expose_provenance();
    let mut out = 0usize;
    for b in 0..usize::BITS {
        let bit = BIT_TABLE[(x >> b) & 1];
        out |= bit << b;
    }
    out
}

#[inline(never)]
fn exposed_store_bits() -> u64 {
    let mut x = 10u64;
    let addr = expose_bits(&mut x as *mut u64);
    let q = std::ptr::with_exposed_provenance_mut::<u64>(addr);
    unsafe { *q = 99; }
    x
}

#[inline(never)]
fn exposed_store_bsearch() -> u64 {
    let mut x = 10u64;
    let addr = expose_bsearch(&mut x as *mut u64);
    let q = std::ptr::with_exposed_provenance_mut::<u64>(addr);
    unsafe { *q = 99; }
    x
}

#[inline(never)]
fn exposed_store_table() -> u64 {
    let mut x = 10u64;
    let addr = expose_table(&mut x as *mut u64);
    let q = std::ptr::with_exposed_provenance_mut::<u64>(addr);
    unsafe { *q = 99; }
    x
}

#[inline(never)]
fn inline_noalias_exposed_store(p: &mut u64) -> u64 {
    *p = 10;
    let x = (p as *mut u64).expose_provenance();
    let mut out = 0usize;
    for b in 0..usize::BITS {
        if (x & (1usize << b)) != 0 {
            out |= 1usize << b;
        }
    }
    let q = std::ptr::with_exposed_provenance_mut::<u64>(out);
    unsafe { *q = 99; }
    *p
}

fn main() {
    println!("repeat: {}", repeat_union_bytes(black_box(7)));
    let mut pair = black_box([1u64, 2u64]);
    println!("wrap_iv: {}", wrapping_induction_alias(&mut pair));
    let mut cell = black_box(0u64);
    println!(
        "exposed: {} {} {} {}",
        exposed_store_bits(),
        exposed_store_bsearch(),
        exposed_store_table(),
        inline_noalias_exposed_store(&mut cell),
    );
    let xs: Vec<u32> = (0..100).collect();
    let e = (3u64, 5u64);
    println!("optional: {} {}", sum_with_optional(black_box(&xs), black_box(None)), sum_with_optional(black_box(&xs), black_box(Some(&e))));
    let items: Vec<[u64; 4]> = (0..40u64).map(|i| [i, i * i, i ^ 7, !i]).collect();
    for n in 0..items.len() {
        let mut out = Vec::new();
        extend_reversed(&mut out, black_box(&items[..n]));
        let h = out.iter().enumerate().fold(0u64, |h, (k, v)| h.wrapping_mul(31).wrapping_add(v[k % 4]));
        print!("{}:{h:x} ", out.len());
    }
    println!();
    let bytes: Vec<u8> = (0..240u32).map(|i| (i * 7 + 3) as u8).collect();
    for (n, step) in [(0, 1), (1, 1), (7, 1), (16, 1), (33, 1), (240, 1), (240, 3), (48, 16)] {
        print!("{:x} ", count_down(black_box(n), black_box(step), &bytes));
    }
    println!();
    println!("{:?} {}", std::str::from_utf8(&ALIGNED.bytes), (ALIGNED as *const AlignAs<[u8], u32> as *const u8 as usize) % 4);
    println!("{:?} {}", TABLE, TABLE.iter().map(|t| t.len()).sum::<usize>());
    unsafe {
        let c = &mut *std::ptr::addr_of_mut!(COUNTERS);
        c[1] += black_box(10);
        println!("{:?}", c);
    }
}
