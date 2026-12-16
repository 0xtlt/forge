#![no_std]

#[derive(Clone, Copy)]
#[repr(C)]
struct Floats(f32, f32);

#[derive(Clone, Copy)]
#[repr(C)]
struct Doubles(f64, f64, f64);

#[derive(Clone, Copy)]
#[repr(C)]
struct Words(u64, u64);

unsafe extern "C" {
    fn packed_named(values: Floats, ...) -> u32;
    fn packed_optional(tag: u64, ...) -> u32;
    fn large_named(tag: u64, values: Doubles, ...) -> u32;
    fn large_optional(tag: u64, ...) -> u32;
    fn crossing(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, ...) -> u32;
}

#[unsafe(no_mangle)]
pub extern "system" fn mainCRTStartup() -> u32 {
    let floats = core::hint::black_box(Floats(1.5, -2.25));
    let doubles = core::hint::black_box(Doubles(2.0, 3.0, 5.0));
    unsafe {
        if packed_named(floats, 41u64) != 1 || packed_optional(17, floats, 41u64) != 1 {
            return 1;
        }
        if large_named(17, doubles, 41u64) != 1 || large_optional(17, doubles, 41u64) != 1 {
            return 2;
        }
        if crossing(1, 2, 3, 4, 5, 6, 7, Words(17, 19), 41u64) != 1 {
            return 3;
        }
    }
    0
}
