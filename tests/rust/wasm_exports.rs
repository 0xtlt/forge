// Exports called from JavaScript (tests/wasm/diff_exports.mjs): the LLVM and
// the Forge build of this `cdylib` get the same arguments and must return
// the same values, and trap on the same calls.
use std::hint::black_box as bb;

#[no_mangle] pub extern "C" fn div_s32(a: i32, b: i32) -> i32 { a / b }
#[no_mangle] pub extern "C" fn rem_s32(a: i32, b: i32) -> i32 { a % b }
#[no_mangle] pub extern "C" fn div_u32(a: u32, b: u32) -> u32 { a / b }
#[no_mangle] pub extern "C" fn rem_u32(a: u32, b: u32) -> u32 { a % b }
#[no_mangle] pub extern "C" fn div_s64(a: i64, b: i64) -> i64 { a / b }
#[no_mangle] pub extern "C" fn rem_s64(a: i64, b: i64) -> i64 { a % b }
#[no_mangle] pub extern "C" fn div_u64(a: u64, b: u64) -> u64 { a / b }
#[no_mangle] pub extern "C" fn rem_u64(a: u64, b: u64) -> u64 { a % b }
#[no_mangle] pub extern "C" fn wdiv_s32(a: i32, b: i32) -> i32 { a.wrapping_div(b) }
#[no_mangle] pub extern "C" fn wrem_s32(a: i32, b: i32) -> i32 { a.wrapping_rem(b) }
#[no_mangle] pub extern "C" fn wdiv_s64(a: i64, b: i64) -> i64 { a.wrapping_div(b) }
#[no_mangle] pub extern "C" fn wrem_s64(a: i64, b: i64) -> i64 { a.wrapping_rem(b) }
#[no_mangle] pub extern "C" fn div_s8(a: i8, b: i8) -> i8 { a.wrapping_div(b) }
#[no_mangle] pub extern "C" fn rem_s8(a: i8, b: i8) -> i8 { a.wrapping_rem(b) }
#[no_mangle] pub extern "C" fn div_u16(a: u16, b: u16) -> u16 { a / b }
#[no_mangle] pub extern "C" fn rem_s16(a: i16, b: i16) -> i16 { a.wrapping_rem(b) }

// 128-bit values cross the boundary as two halves and come back through memory.
static mut OUT: [u64; 2] = [0; 2];
fn put(v: u128) -> *const u64 {
    unsafe {
        let p = &raw mut OUT;
        (*p)[0] = v as u64;
        (*p)[1] = (v >> 64) as u64;
        p as *const u64
    }
}
fn wide(lo: u64, hi: u64) -> u128 { (hi as u128) << 64 | lo as u128 }
#[no_mangle] pub extern "C" fn div_s128(al: u64, ah: u64, bl: u64, bh: u64) -> *const u64 { put((wide(al, ah) as i128).wrapping_div(wide(bl, bh) as i128) as u128) }
#[no_mangle] pub extern "C" fn rem_s128(al: u64, ah: u64, bl: u64, bh: u64) -> *const u64 { put((wide(al, ah) as i128).wrapping_rem(wide(bl, bh) as i128) as u128) }
#[no_mangle] pub extern "C" fn div_u128(al: u64, ah: u64, bl: u64, bh: u64) -> *const u64 { put(wide(al, ah) / wide(bl, bh)) }
#[no_mangle] pub extern "C" fn rem_u128(al: u64, ah: u64, bl: u64, bh: u64) -> *const u64 { put(wide(al, ah) % wide(bl, bh)) }
#[no_mangle] pub extern "C" fn mul_128(al: u64, ah: u64, bl: u64, bh: u64) -> *const u64 { put(wide(al, ah).wrapping_mul(wide(bl, bh))) }
#[no_mangle] pub extern "C" fn shl_128(al: u64, ah: u64, s: u32) -> *const u64 { put(wide(al, ah).wrapping_shl(s)) }
#[no_mangle] pub extern "C" fn sar_128(al: u64, ah: u64, s: u32) -> *const u64 { put((wide(al, ah) as i128).wrapping_shr(s) as u128) }
#[no_mangle] pub extern "C" fn rotl_128(al: u64, ah: u64, s: u32) -> *const u64 { put(wide(al, ah).rotate_left(s)) }
#[no_mangle] pub extern "C" fn mulo_128(al: u64, ah: u64, bl: u64, bh: u64) -> u32 { (wide(al, ah) as i128).overflowing_mul(wide(bl, bh) as i128).1 as u32 | ((wide(al, ah).overflowing_mul(wide(bl, bh)).1 as u32) << 1) }
#[no_mangle] pub extern "C" fn f64_to_128(x: f64) -> *const u64 { put((x as i128 as u128) ^ (x as u128).rotate_left(1)) }
#[no_mangle] pub extern "C" fn i128_to_f64(lo: u64, hi: u64) -> f64 { wide(lo, hi) as i128 as f64 + wide(lo, hi) as f64 }

// Indirect calls: every table entry has its own signature, a wrong type
// index would trap in `call_indirect`.
fn f_i(x: i32) -> i32 { x.wrapping_mul(3) }
fn f_l(x: i64) -> i64 { x.wrapping_mul(5) }
fn f_f(x: f32) -> f32 { x * 0.5 }
fn f_d(x: f64) -> f64 { x * 0.25 }
fn f_il(x: i32, y: i64) -> i64 { y.wrapping_sub(x as i64) }
fn f_li(x: i64, y: i32) -> i64 { x.wrapping_add(y as i64) }
fn f_w(x: u128) -> u128 { x.wrapping_mul(0x1_0000_0001) }
fn f_p(x: u64) -> (u64, u64) { (!x, x.rotate_left(5)) }
fn f_v() {}
#[no_mangle]
pub extern "C" fn indirect(sel: u32, x: i32) -> f64 {
    match sel % 9 {
        0 => bb(f_i as fn(i32) -> i32)(x) as f64,
        1 => bb(f_l as fn(i64) -> i64)(x as i64) as f64,
        2 => bb(f_f as fn(f32) -> f32)(x as f32) as f64,
        3 => bb(f_d as fn(f64) -> f64)(x as f64),
        4 => bb(f_il as fn(i32, i64) -> i64)(x, 1 << 40) as f64,
        5 => bb(f_li as fn(i64, i32) -> i64)(1 << 41, x) as f64,
        6 => bb(f_w as fn(u128) -> u128)(x as u128) as f64,
        7 => { let (a, b) = bb(f_p as fn(u64) -> (u64, u64))(x as u64); (a ^ b) as f64 }
        _ => { bb(f_v as fn())(); x as f64 }
    }
}

// The shadow stack pointer stays 16-byte aligned at every depth.
#[repr(align(16))]
struct A16([u8; 48]);
#[no_mangle]
pub extern "C" fn stack_align(depth: u32, salt: u8) -> u32 {
    let a = bb(A16([salt; 48]));
    let small = bb([salt; 5]);
    let p = &a as *const A16 as u32;
    let bad = (p & 15) + (a.0[47] ^ small[4]) as u32;
    if depth == 0 { bad } else { bad + stack_align(depth - 1, salt.wrapping_add(1)) }
}

// Data relocations: pointers to data (with addends) and to functions inside statics.
static BYTES: [u8; 16] = *b"0123456789abcdef";
struct Rec { name: &'static str, tail: &'static [u8], f: fn(i32) -> i32, next: Option<&'static Rec> }
static R0: Rec = Rec { name: "zero", tail: BYTES.split_at(11).1, f: f_i, next: None };
static R1: Rec = Rec { name: "first", tail: BYTES.split_at(3).1, f: f_neg, next: Some(&R0) };
fn f_neg(x: i32) -> i32 { x.wrapping_neg() }
#[no_mangle]
pub extern "C" fn relocs(i: u32, x: i32) -> i32 {
    let mut r = bb(&R1);
    for _ in 0..i { if let Some(n) = r.next { r = n; } }
    (r.f)(x).wrapping_add(r.name.len() as i32 * 1000).wrapping_add(r.tail[i as usize % r.tail.len()] as i32 * 100_000)
}

// Loads and stores at constant offsets from a pointer, a stack slot and a static.
#[repr(C)]
pub struct Fields { a: u8, b: u16, c: u32, d: u64, e: f32, f: f64, g: i8, h: i16 }
static mut GLOBAL: Fields = Fields { a: 1, b: 2, c: 3, d: 4, e: 5.0, f: 6.0, g: -7, h: -8 };
#[inline(never)]
fn bump(p: &mut Fields, k: u32) -> f64 {
    p.a = p.a.wrapping_add(k as u8);
    p.b = p.b.wrapping_mul(3).wrapping_add(k as u16);
    p.c ^= k.rotate_left(7);
    p.d = p.d.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(k as u64);
    p.e += k as f32;
    p.f = p.f * 1.5 - k as f64;
    p.g = p.g.wrapping_sub(k as i8);
    p.h = p.h.wrapping_add((k as i16).wrapping_mul(17));
    p.a as f64 + p.b as f64 + p.c as f64 + (p.d % 1000) as f64 + p.e as f64 + p.f + p.g as f64 + p.h as f64
}
#[no_mangle]
pub extern "C" fn fields(k: u32) -> f64 {
    let mut local = Fields { a: 9, b: 8, c: 7, d: 6, e: 5.5, f: 4.5, g: 3, h: 2 };
    let mut acc = 0.0;
    for i in 0..4 { acc += bump(bb(&mut local), k.wrapping_add(i)); }
    acc + unsafe { bump(&mut *(&raw mut GLOBAL), k) }
}

#[no_mangle]
pub extern "C" fn switchy(x: u32) -> u32 {
    let mut acc = 0u32;
    for i in 0..x % 13 {
        acc = match (x.wrapping_add(i)) % 11 {
            0 => acc.wrapping_add(17),
            1 => acc ^ 0xdead,
            2 => acc.rotate_left(3),
            3 => acc.wrapping_mul(7),
            5 => acc.wrapping_sub(i),
            7 => !acc,
            9 => acc >> 1,
            _ => acc.wrapping_add(x),
        };
        if acc == 42 { break; }
    }
    acc
}

// Custom sections from `#[link_section]` (matching wasm-bindgen metadata,
// tightly concatenated, plus a `#[used]` static and a referenced static).
#[link_section = "__wasm_bindgen_unstable"]
static WB_META_A: [u8; 6] = *b"forge:";
#[link_section = "__wasm_bindgen_unstable"]
static WB_META_B: [u8; 4] = *b"meta";
#[used]
#[link_section = "custom_used"]
static CUSTOM_USED: [u8; 4] = [1, 2, 3, 4];
#[link_section = "custom_ref"]
static CUSTOM_REF: [u8; 4] = *b"REFD";

#[no_mangle]
pub extern "C" fn custom_ref_sum() -> u32 {
    let p = bb(CUSTOM_REF.as_ptr());
    unsafe { (*p as u32) + (*p.add(1) as u32) + (*p.add(2) as u32) + (*p.add(3) as u32) }
}
