#![no_std]
#[unsafe(no_mangle)]
pub static mut forge_shared: [i32; 4] = [7, 11, 13, 17];
#[unsafe(no_mangle)]
pub extern "C" fn check_shared() -> i32 {
    unsafe { forge_shared[1] + forge_shared[3] }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn check_variadic(x: f64, take: i32, mut args: ...) -> u64 {
    let extra = if take == 0 {
        0
    } else {
        unsafe { args.next_arg::<u32>() }
    };
    x.to_bits() ^ u64::from(extra)
}

// These ordinary integer signatures expose the physical Windows ARM64
// variadic argument slots independently of rustc's HFA classification.
#[unsafe(no_mangle)]
pub extern "C" fn packed_named(word: u64, tail: u64) -> u32 {
    let packed = u64::from(1.5f32.to_bits()) | (u64::from((-2.25f32).to_bits()) << 32);
    u32::from(word == packed && tail == 41)
}

#[unsafe(no_mangle)]
pub extern "C" fn packed_optional(tag: u64, word: u64, tail: u64) -> u32 {
    u32::from(tag == 17) & packed_named(word, tail)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn large_named(tag: u64, values: *const [f64; 3], tail: u64) -> u32 {
    u32::from(tag == 17 && tail == 41 && unsafe { *values } == [2.0, 3.0, 5.0])
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn large_optional(tag: u64, values: *const [f64; 3], tail: u64) -> u32 {
    unsafe { large_named(tag, values, tail) }
}

#[unsafe(no_mangle)]
pub extern "C" fn crossing(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, lo: u64, hi: u64, tail: u64) -> u32 {
    let prefix = a + b + c + d + e + f + g;
    u32::from(prefix == 28 && lo == 17 && hi == 19 && tail == 41)
}
