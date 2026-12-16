use std::{arch::asm, hint::black_box};

#[link(name = "ntdll")]
unsafe extern "system" {
    fn RtlLookupFunctionEntry(
        pc: usize,
        image: *mut usize,
        history: *mut std::ffi::c_void,
    ) -> *const std::ffi::c_void;
}

fn main() {
    let value: u64;
    let teb: usize;
    let fp: f64;
    let pc: usize;
    unsafe {
        asm!(
            "adr {pc}, 2f",
            "2: mov {teb}, x18",
            "mov x20, {v}",
            "add x20, x20, #7",
            "fmov d11, x20",
            "mov {out}, x20",
            pc = out(reg) pc,
            teb = out(reg) teb,
            v = in(reg) black_box(41u64),
            out = out(reg) value,
            out("x20") _,
            lateout("d11") fp,
            options(nostack),
        );
    }
    let mut image = 0;
    assert!(!unsafe { RtlLookupFunctionEntry(pc, &mut image, std::ptr::null_mut()) }.is_null());
    assert_ne!(teb, 0);
    assert_eq!((value, fp.to_bits()), (48, 48));
    println!("Windows register inputs and outputs agree");
}
