#![no_std]

// This object is compiled with LLVM, the backend that produced the variadic
// callee. The independent caller uses only ordinary scalar/pointer arguments.
#[repr(C)]
struct FloatPair(f32, f32);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Triple(f64, f64, f64);

#[inline(never)]
unsafe extern "C" fn pair(p: FloatPair, mut args: ...) -> u32 {
    u32::from(p.0 == 1.5)
        | (u32::from(p.1 == -2.25) << 1)
        | (u32::from(unsafe { args.next_arg::<u64>() } == 41) << 2)
}

#[inline(never)]
unsafe extern "C" fn triple(p: Triple, mut args: ...) -> u32 {
    u32::from(p.0 == 2.0)
        | (u32::from(p.1 == 3.0) << 1)
        | (u32::from(p.2 == 5.0) << 2)
        | (u32::from(unsafe { args.next_arg::<u64>() } == 41) << 3)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bridge_pair(x: f32, y: f32, sentinel: u64) -> u32 {
    let f = core::hint::black_box(pair as unsafe extern "C" fn(FloatPair, ...) -> u32);
    unsafe { f(FloatPair(x, y), sentinel) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bridge_triple(p: *const Triple, sentinel: u64) -> u32 {
    let f = core::hint::black_box(triple as unsafe extern "C" fn(Triple, ...) -> u32);
    unsafe { f(p.read(), sentinel) }
}
