#[repr(C)]
#[derive(Debug, PartialEq)]
pub struct Pair { sum: u64, mix: f64 }
unsafe extern "sysv64" {
    fn c_sysv(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, h: u64, x: f64, y: f64) -> Pair;
    fn c_invoke_rust() -> Pair;
}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "sysv64" fn rust_sysv(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, h: u64, x: f64, y: f64) -> Pair {
    Pair { sum: a + b*2 + c*3 + d*4 + e*5 + f*6 + g*7 + h*8, mix: x * 2.0 + y }
}
fn main() {
    by_value_arguments();
    let p = unsafe { c_sysv(1,2,3,4,5,6,7,8,1.25,2.5) };
    assert_eq!(p, Pair { sum: 204, mix: 5.0 });
    let fp: unsafe extern "sysv64" fn(u64,u64,u64,u64,u64,u64,u64,u64,f64,f64)->Pair = std::hint::black_box(c_sysv);
    let q = unsafe { fp(8,7,6,5,4,3,2,1,2.5,1.25) };
    assert_eq!(q, Pair { sum: 120, mix: 6.25 });
    let r = unsafe { c_invoke_rust() };
    assert_eq!(r, p);
    println!("{p:?} {q:?} {r:?}");
}

use std::hint::black_box;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Odd(pub [u8; 19]);
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Aligned(pub [u64; 8]);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Large(pub [u64; 49]);
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Two(pub u64, pub u64);

unsafe extern "C" {
    fn c_stack(first: u64, odd: Odd, aligned: Aligned, large: Large, tail: u64, flag: f64) -> u64;
    fn c_to_rust() -> u64;
    fn c_crowded(a: u64, b: u64, c: u64, d: u64, e: u64, p: Two, tail: u64) -> u64;
}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn rust_stack(
    first: u64,
    mut odd: Odd,
    aligned: Aligned,
    mut large: Large,
    tail: u64,
    flag: f64,
) -> u64 {
    let a = black_box(&mut odd);
    let b = black_box(&aligned);
    let c = black_box(&mut large);
    assert_eq!((b as *const Aligned as usize) % 64, 0);
    let value =
        first + u64::from(a.0[0]) + u64::from(a.0[18]) + b.0[7] + c.0[48] + tail + flag as u64;
    a.0[18] = 233;
    c.0[48] = 331;
    value
}
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn rust_crowded(a: u64, b: u64, c: u64, d: u64, e: u64, p: Two, tail: u64) -> u64 {
    a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * p.0 + 7 * p.1 + 8 * tail
}
fn by_value_arguments() {
    let mut odd = Odd([0; 19]);
    odd.0[0] = 3;
    odd.0[18] = 5;
    let mut aligned = Aligned([0; 8]);
    aligned.0[7] = 7;
    let mut large = Large([0; 49]);
    large.0[48] = 11;
    assert_eq!(
        unsafe { black_box(c_stack)(2, odd, aligned, large, 13, 17.0) },
        58
    );
    assert_eq!(unsafe { c_to_rust() }, 58 + 204);
    assert_eq!(unsafe { c_crowded(1, 2, 3, 4, 5, Two(6, 7), 8) }, 204);
    assert_eq!(black_box(odd.0[18]), 5);
    assert_eq!(black_box(large.0[48]), 11);
}
