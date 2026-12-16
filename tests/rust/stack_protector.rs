//! `-Z stack-protector`: `copy_into_buffer(n)` copies `n` bytes into a
//! 16-byte stack buffer without a bounds check. With `strong` or `all` an
//! `n` past the buffer must end in `__stack_chk_fail` (SIGABRT) before the
//! function returns (see `tests/run_stack_protector.sh`).
use std::hint::black_box;

#[inline(never)]
fn copy_into_buffer(input: &[u8]) -> u8 {
    let mut buf = [0u8; 16];
    // Deliberately unchecked: an `input` longer than 16 bytes overflows `buf`.
    unsafe { std::ptr::copy_nonoverlapping(input.as_ptr(), buf.as_mut_ptr(), input.len()) };
    black_box(&mut buf);
    buf[0]
}

#[inline(never)]
fn leaf(x: u64) -> u64 {
    black_box(x).wrapping_mul(3)
}

fn main() {
    let n: usize = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(16);
    let data = vec![b'A'; n];
    let first = copy_into_buffer(black_box(&data));
    println!("ok {first} {}", leaf(14));
}
