#![no_std]
#[link(name = "provider", kind = "dylib")]
unsafe extern "C" {
    #[link_name = "forge_shared"]
    static mut SHARED: [i32; 4];
    fn check_shared() -> i32;
    fn check_variadic(x: f64, take: i32, ...) -> u64;
}
#[unsafe(no_mangle)]
pub extern "system" fn mainCRTStartup() -> u32 {
    unsafe {
        if SHARED[3] != 17 {
            return 1;
        }
        SHARED[1] = SHARED[0] * 5;
        if check_shared() != 52 {
            return 2;
        }
        let raw = core::hint::black_box(0x4023_5067_89ab_cdef);
        let x = f64::from_bits(raw);
        let indirect =
            core::hint::black_box(check_variadic as unsafe extern "C" fn(f64, i32, ...) -> u64);
        if check_variadic(x, 0) != raw
            || indirect(x, 0) != raw
            || check_variadic(x, 1, 73u32) != (raw ^ 73)
        {
            return 3;
        }
    }
    0
}
