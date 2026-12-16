#![feature(c_variadic_int128)]
use std::ffi::c_void;
use std::hint::black_box;

#[link(name = "ntdll")]
unsafe extern "system" {
    fn RtlCaptureStackBackTrace(
        skip: u32,
        take: u32,
        frames: *mut *mut c_void,
        hash: *mut u32,
    ) -> u16;
    fn RtlLookupFunctionEntry(pc: usize, image: *mut usize, history: *mut c_void) -> *const c_void;
}
#[inline(never)]
fn captured_parent() -> bool {
    let mut frames = [std::ptr::null_mut(); 24];
    let mut image = 0;
    unsafe {
        let n = RtlCaptureStackBackTrace(
            0,
            frames.len() as u32,
            frames.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        let expected = RtlLookupFunctionEntry(
            parent as *const () as usize,
            &mut image,
            std::ptr::null_mut(),
        );
        assert!(!expected.is_null());
        frames[..n as usize].iter().any(|&a| {
            RtlLookupFunctionEntry(a as usize, &mut image, std::ptr::null_mut()) == expected
        })
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
unsafe extern "C" fn cross(
    a: u64,
    b: u64,
    c: u64,
    d: f64,
    e: u64,
    f: u64,
    g: u64,
    mut args: ...
) -> u64 {
    let mut total = a + b + c + (d as u64) + e + f + g;
    for _ in 0..5 {
        total += unsafe { args.next_arg::<u64>() };
    }
    let mut copy = args.clone();
    let h = unsafe { copy.next_arg::<f64>() } as u64;
    let i = unsafe { args.next_arg::<f64>() } as u64;
    assert!(
        captured_parent(),
        "stack walk did not reach the variadic caller"
    );
    total + h + i
}

#[unsafe(no_mangle)]
#[inline(never)]
unsafe extern "C" fn crowded(
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    ninth: u32,
    mut args: ...
) -> u64 {
    u64::from(ninth) + unsafe { args.next_arg::<u64>() } + unsafe { args.next_arg::<f64>() } as u64
}

#[inline(never)]
fn parent(x: u64) -> u64 {
    let addr =
        black_box(cross as unsafe extern "C" fn(u64, u64, u64, f64, u64, u64, u64, ...) -> u64);
    let n = unsafe {
        addr(
            x, 2, 3, 4.0, 5, 6, 7, 8u64, 9u64, 10u64, 11u64, 12u64, 13.0f64,
        )
    };
    black_box(n) + 1
}

#[unsafe(no_mangle)]
#[inline(never)]
unsafe extern "C" fn wide(tag: u64, mut args: ...) -> u64 {
    let head = unsafe { args.next_arg::<u128>() };
    let middle = unsafe { args.next_arg::<u64>() };
    let mut copy = args.clone();
    let tail = unsafe { copy.next_arg::<u128>() };
    tag + head as u64 + (head >> 64) as u64 + middle + tail as u64 + (tail >> 64) as u64
}
#[unsafe(no_mangle)]
#[inline(never)]
unsafe extern "C" fn near_stack(
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    _: u64,
    tag: u64,
    mut args: ...
) -> u64 {
    let wide = unsafe { args.next_arg::<u128>() };
    tag + wide as u64 + (wide >> 64) as u64 + unsafe { args.next_arg::<u64>() }
}
unsafe extern "C" {
    fn bridge_pair(x: f32, y: f32, sentinel: u64) -> u32;
    fn bridge_triple(p: *const [f64; 3], sentinel: u64) -> u32;
}

fn main() {
    assert_eq!(unsafe { bridge_pair(1.5, -2.25, 41) }, 7);
    assert_eq!(unsafe { bridge_triple(&[2.0, 3.0, 5.0], 41) }, 15);
    let a = (2u128 << 64) | 3;
    let b = (5u128 << 64) | 7;
    assert_eq!(unsafe { black_box(wide)(11, a, 13u64, b) }, 41);
    assert_eq!(
        unsafe { black_box(near_stack)(1, 2, 3, 4, 5, 6, 7, a, 17u64) },
        29
    );

    assert_eq!(parent(black_box(1)), 105);
    assert_eq!(
        unsafe { crowded(1, 2, 3, 4, 5, 6, 7, 8, 9, 111u64, 7.0f64) },
        127
    );
    println!("variadic register and stack arguments and the parent frame agree");
}
