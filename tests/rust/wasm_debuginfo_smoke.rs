// Regression smoke test for wasm32 `-C debuginfo=2` compatibility with
// Binaryen 129 `wasm-opt --debuginfo` and `wasm-opt -Oz --debuginfo`.
//
// Exercises the control-flow shapes that previously emitted branches targeting
// `if` labels (rotated loops with two latches, single-latch rotated loops
// inside `if`, nested rotated loops, and nested `if`/`else` guards across
// multiple functions) while retaining DWARF debug sections in the linked module.

use std::hint::black_box as bb;

#[no_mangle]
pub extern "C" fn rot_two_latches_a(n: u32) -> u32 {
    let mut i = 0u32;
    let mut acc = 0u32;
    while i < n {
        if (i & 1) != 0 {
            acc = acc.wrapping_add(bb(i).wrapping_mul(3));
        } else {
            acc = acc.wrapping_add(bb(i) ^ 7);
        }
        i = i.wrapping_add(1);
    }
    acc
}

#[no_mangle]
pub extern "C" fn rot_two_latches_b(n: u32, seed: u32) -> u32 {
    let mut i = 0u32;
    let mut acc = seed;
    loop {
        if i == n {
            break;
        }
        if (i & 3) == 0 {
            acc = acc.rotate_left(1).wrapping_add(bb(i));
        } else {
            acc = acc.wrapping_mul(5).wrapping_add(bb(i) | 1);
        }
        i = i.wrapping_add(1);
    }
    acc
}

#[no_mangle]
pub extern "C" fn rot_single_latch_early_return(n: u32, stop: u32) -> u32 {
    let mut i = 0u32;
    let mut acc = 0u32;
    while i < n {
        if i == stop {
            return acc.wrapping_add(bb(10));
        }
        acc = acc.wrapping_add(bb(i));
        i = i.wrapping_add(1);
    }
    acc
}

#[no_mangle]
pub extern "C" fn nested_rot_loops(n: u32, m: u32) -> u32 {
    let mut acc = 0u32;
    let mut i = 0u32;
    while i < n {
        let mut j = 0u32;
        while j < m {
            if (j & 1) != 0 {
                acc = acc.wrapping_add(bb(j));
            } else {
                acc = acc.wrapping_add(bb(i));
            }
            j = j.wrapping_add(1);
        }
        i = i.wrapping_add(1);
    }
    acc
}

#[no_mangle]
pub extern "C" fn nested_if_else_guard_a(a: i32, b: i32, c: i32) -> i32 {
    if a == 0 {
        let x = bb(b).wrapping_add(c);
        if b == 1 {
            return x;
        }
    } else {
        let x = bb(b).wrapping_mul(c);
        if c == 1 {
            return x;
        }
    }
    bb(b).wrapping_sub(c)
}

#[no_mangle]
pub extern "C" fn nested_if_else_guard_b(a: i32, b: i32, c: i32) -> i32 {
    let out = if a < 0 {
        let x = bb(b).wrapping_add(c).wrapping_add(1);
        if b == 2 {
            return x;
        }
        x ^ a
    } else {
        let x = bb(b).wrapping_mul(c).wrapping_add(2);
        if c == 2 {
            return x;
        }
        x ^ c
    };
    out.wrapping_add(bb(b).wrapping_sub(c))
}

// Pull in a minimal std allocation + formatting path so `rust-lld` preserves
// sysroot DWARF sections (`.debug_info`, `.debug_line`) under `-C debuginfo=2`.
#[no_mangle]
pub extern "C" fn std_dwarf_anchor(n: u32) -> u32 {
    let len = (n as usize).min(32);
    let mut v = Vec::with_capacity(len);
    for i in 0..len as u32 {
        v.push(rot_two_latches_a(i) ^ rot_two_latches_b(i, n));
    }
    let s = format!("{}:{:?}", v.len(), v.last());
    v.into_iter().fold(s.len() as u32, u32::wrapping_add)
}
