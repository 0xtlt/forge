// `become` runs in constant stack space at every optimization level: each
// chain below is a million calls deep, far more than the stack holds frames.
#![allow(incomplete_features)]
#![feature(explicit_tail_calls)]

use std::hint::black_box;

const DEPTH: u64 = 1_000_000;

fn count(curr: u64, top: u64) -> u64 {
    if black_box(curr) >= top {
        curr
    } else {
        become count(curr + 1, top)
    }
}

// A `bool` result comes back unmasked.
fn is_even(n: u64) -> bool {
    if n == 0 {
        return true;
    }
    become is_odd(n - 1)
}

fn is_odd(n: u64) -> bool {
    if n == 0 {
        return false;
    }
    become is_even(n - 1)
}

// Two result registers.
fn fib_pair(n: u64, a: u64, b: u64) -> (u64, u64) {
    if n == 0 {
        return (a, b);
    }
    become fib_pair(n - 1, b, a.wrapping_add(b))
}

// The result is written through the caller's return slot.
#[derive(Debug, PartialEq)]
struct Wide {
    steps: u64,
    sum: u64,
    tag: [u64; 4],
}

fn wide(n: u64, sum: u64) -> Wide {
    if n == 0 {
        return Wide { steps: DEPTH, sum, tag: [1, 2, 3, 4] };
    }
    become wide(n - 1, sum.wrapping_add(n))
}

// Through a function pointer.
fn hop(n: u64, next: fn(u64, u64) -> u64, acc: u64) -> u64 {
    if n == 0 {
        return acc;
    }
    let f: fn(u64, fn(u64, u64) -> u64, u64) -> u64 = black_box(hop);
    become f(n - 1, next, next(acc, n))
}

fn mix(acc: u64, n: u64) -> u64 {
    acc.rotate_left(5) ^ n
}

// Through a vtable: one hop, the method does the work.
trait Walk {
    fn walk(&self, n: u64, acc: u64) -> u64;
}

struct Stride(u64);

impl Walk for Stride {
    fn walk(&self, n: u64, acc: u64) -> u64 {
        acc.wrapping_add(n.wrapping_mul(self.0))
    }
}

fn relay(walker: &dyn Walk, n: u64, acc: u64) -> u64 {
    become walker.walk(n, acc)
}

// A local kept in a stack slot, dead by the time of the call.
fn scratch(n: u64, acc: u64) -> u64 {
    if n == 0 {
        return acc;
    }
    let next = {
        let buf = [acc, n, acc ^ n];
        let at = black_box(n as usize) % 3;
        buf[at].wrapping_add(buf[(at + 1) % 3]) ^ buf[(at + 2) % 3]
    };
    become scratch(n - 1, next)
}

// Unit result, and a callee that is no call at all.
fn drain(n: u64, total: &mut u64) {
    if n == 0 {
        return;
    }
    *total += n;
    become drain(n - 1, total)
}

#[allow(dropping_copy_types)]
unsafe fn forget_byte(p: *mut u8) {
    unsafe {
        become std::ptr::drop_in_place(p)
    }
}

fn main() {
    let depth = black_box(DEPTH);
    assert_eq!(count(0, depth), DEPTH);
    assert!(is_even(depth));
    assert!(!is_odd(depth));

    let (mut a, mut b) = (0u64, 1u64);
    let (mut hopped, mut scratched, mut sum) = (7u64, 1u64, 0u64);
    for n in (1..=DEPTH).rev() {
        (a, b) = (b, a.wrapping_add(b));
        hopped = mix(hopped, n);
        let buf = [scratched, n, scratched ^ n];
        let at = n as usize % 3;
        scratched = buf[at].wrapping_add(buf[(at + 1) % 3]) ^ buf[(at + 2) % 3];
        sum += n;
    }
    assert_eq!(fib_pair(depth, 0, 1), (a, b));
    assert_eq!(wide(depth, 0), Wide { steps: DEPTH, sum, tag: [1, 2, 3, 4] });
    assert_eq!(hop(depth, mix, 7), hopped);
    assert_eq!(relay(black_box(&Stride(3)), depth, 1), 3 * DEPTH + 1);
    assert_eq!(scratch(depth, 1), scratched);

    let mut total = 0;
    drain(depth, &mut total);
    assert_eq!(total, sum);

    let mut byte = 9u8;
    unsafe { forget_byte(&mut byte) };
    assert_eq!(byte, 9);
    println!("ok");
}
