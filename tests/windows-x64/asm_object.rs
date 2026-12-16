#![no_std]
use core::arch::{asm, global_asm, naked_asm};

global_asm!(".globl asm_double", "asm_double:", "lea eax, [rcx + rcx]", "ret");
global_asm!(".globl asm_triple", "asm_triple:", "leal (%rcx,%rcx,2), %eax", "ret", options(att_syntax));

unsafe extern "C" {
    fn asm_double(x: i32) -> i32;
    fn asm_triple(x: i32) -> i32;
}

#[unsafe(naked)]
#[unsafe(no_mangle)]
pub extern "C" fn naked_add(x: i32, y: i32) -> i32 {
    naked_asm!("lea eax, [rcx + rdx]", "ret");
}

#[unsafe(no_mangle)]
pub extern "C" fn check_asm(x: i32) -> i32 {
    let mut n = x;
    unsafe {
        asm!("add {n:e}, 5", n = inout(reg) n, options(nomem, nostack));
        naked_add(asm_double(x), asm_triple(x)) + n
    }
}
