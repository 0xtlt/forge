// RtlVirtualUnwind at a RET must use the already-restored caller state.
use std::{ffi::c_void, hint::black_box, ptr};

#[repr(C)]
struct RuntimeFunction {
    begin: u32,
    unwind: u32,
}

#[repr(C, align(16))]
struct Context {
    flags: u32,
    cpsr: u32,
    x: [u64; 31],
    sp: u64,
    pc: u64,
    // NEON, floating-point status and hardware debug registers.
    extended: [u8; 0x390 - 0x110],
}

#[link(name = "ntdll")]
unsafe extern "system" {
    fn RtlLookupFunctionEntry(
        pc: u64,
        image: *mut u64,
        history: *mut c_void,
    ) -> *const RuntimeFunction;
    fn RtlVirtualUnwind(
        kind: u32,
        image: u64,
        pc: u64,
        entry: *const RuntimeFunction,
        context: *mut Context,
        handler_data: *mut *mut c_void,
        frame: *mut u64,
        pointers: *mut c_void,
    ) -> *mut c_void;
}

#[inline(never)]
fn sink(x: &mut u64) {
    *black_box(x) += 7;
}

#[inline(never)]
extern "C" fn subject(mut x: u64) -> u64 {
    sink(&mut x);
    x * 3
}

fn main() {
    assert_eq!(subject(black_box(3)), 30);
    assert_eq!(size_of::<Context>(), 0x390);
    let mut image = 0;
    unsafe {
        let entry =
            RtlLookupFunctionEntry(subject as *const () as u64, &mut image, ptr::null_mut());
        assert!(!entry.is_null(), "missing runtime function");
        let r = &*entry;
        let words = if r.unwind & 3 == 0 {
            *((image + u64::from(r.unwind)) as *const u32) & 0x3ffff
        } else {
            (r.unwind >> 2) & 0x7ff
        };
        let body =
            std::slice::from_raw_parts((image + u64::from(r.begin)) as *const u32, words as usize);
        let mut checked = 0;
        for insn in body.iter().filter(|&&word| word == 0xd65f03c0) {
            // Use valid, distinct caller FP and SP with room for an incorrect
            // unwinder to read a frame. No stack pointer of this process is changed.
            let scratch = [0u128; 128];
            let mut ctx: Context = std::mem::zeroed();
            let sp = ptr::from_ref(&scratch[32]) as u64;
            let fp = ptr::from_ref(&scratch[64]) as u64;
            let lr = sink as *const () as u64;
            ctx.flags = 0x0040_0003; // CONTEXT_ARM64_CONTROL | CONTEXT_ARM64_INTEGER
            ctx.pc = ptr::from_ref(insn) as u64;
            ctx.sp = sp;
            ctx.x[29] = fp;
            ctx.x[30] = lr;
            let mut frame = 0;
            let mut handler = ptr::null_mut();
            RtlVirtualUnwind(
                0,
                image,
                ctx.pc,
                entry,
                &mut ctx,
                &mut handler,
                &mut frame,
                ptr::null_mut(),
            );
            assert_eq!((ctx.sp, ctx.x[29], ctx.pc), (sp, fp, lr));
            checked += 1;
        }
        assert!(checked > 0, "no return in framed function");
    }
    println!("caller state restored at return");
}
