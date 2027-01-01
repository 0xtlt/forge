//! What native.go calls through cgo: Rust around the C of native.c.
use std::collections::BTreeMap;
use std::fmt::Write as _;

use kernels_sys::{kernel_axpy, kernel_mix};

/// The elements of a slice of Go's.
unsafe fn slice<'a, T>(p: *const T, n: usize) -> &'a [T] {
    if n == 0 { &[] } else { unsafe { std::slice::from_raw_parts(p, n) } }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_digest(p: *const u64, n: usize) -> u64 {
    unsafe { slice(p, n) }.iter().fold(n as u64, |h, &v| unsafe { kernel_mix(h, v) })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_axpy(a: f64, x: *const f64, y: *mut f64, n: usize) {
    for i in 0..n {
        unsafe { *y.add(i) = kernel_axpy(a, *x.add(i), *y.add(i)) };
    }
}

/// Goes back to Go for every element.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_each(f: extern "C" fn(usize, u64) -> u64, context: usize, p: *const u64, n: usize) -> u64 {
    unsafe { slice(p, n) }.iter().fold(0, |sum: u64, &v| sum.wrapping_add(f(context, v)))
}

/// How often each byte occurs, as text in memory of Rust's.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_histogram(p: *const u8, n: usize, len: *mut usize) -> *mut u8 {
    let mut counts = BTreeMap::new();
    for &b in unsafe { slice(p, n) } {
        *counts.entry(b).or_insert(0u32) += 1;
    }
    let mut text = String::new();
    for (b, n) in counts {
        let _ = write!(text, "{b}:{n} ");
    }
    let text = text.into_bytes().into_boxed_slice();
    unsafe { *len = text.len() };
    Box::into_raw(text).cast()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_free(p: *mut u8, n: usize) {
    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, n)) });
}
