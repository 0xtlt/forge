// Windows delivers BRK 0xf000 to a vectored breakpoint handler with the
// interrupted register state. Check two distinct explicit asm operands.
use std::{arch::asm, ffi::c_void, hint::black_box};

#[repr(C)]
struct ContextPrefix {
    flags: u32,
    cpsr: u32,
    x: [u64; 31],
}

#[repr(C)]
struct ExceptionPointers {
    // ExceptionCode is the first DWORD of EXCEPTION_RECORD.
    code: *const u32,
    context: *const ContextPrefix,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn AddVectoredExceptionHandler(first: u32, handler: unsafe extern "system" fn(*const ExceptionPointers) -> i32) -> *mut c_void;
}

unsafe extern "system" fn inspect(pointers: *const ExceptionPointers) -> i32 {
    let pointers = unsafe { &*pointers };
    if unsafe { *pointers.code } != 0x8000_0003 {
        return 0; // EXCEPTION_CONTINUE_SEARCH
    }
    let ctx = unsafe { &*pointers.context };
    println!("breakpoint registers {} {}", ctx.x[0], ctx.x[8]);
    std::process::exit(i32::from(ctx.x[0] != 26 || ctx.x[8] != 18));
}

#[inline(never)]
fn breakpoint(a: u64, b: u64) -> ! {
    unsafe {
        asm!("brk #0xf000", in("x0") a * 3 + b, in("x8") b + 13, options(noreturn));
    }
}

fn main() {
    assert!(!unsafe { AddVectoredExceptionHandler(1, inspect) }.is_null());
    breakpoint(black_box(7), black_box(5));
}
