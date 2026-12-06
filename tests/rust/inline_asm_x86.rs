// x86 inline assembly: implicit registers, modifiers, memory, labels and
// output/input overlap. Compile with LLVM and Forge and compare stdout.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::asm, hint::black_box};
    #[inline(never)]
    fn wide64(hi: u64, lo: u64, divisor: u64) -> (u64, u64) {
        let (q, r);
        unsafe {
            asm!("div {0:r}", in(reg) divisor, inout("rdx") hi => r, inout("rax") lo => q, options(pure, nomem, nostack));
        }
        (q, r)
    }
    #[inline(never)]
    fn wide32(hi: u32, lo: u32, divisor: u32) -> (u32, u32) {
        let (q, r);
        unsafe {
            asm!("div {0:e}", in(reg) divisor, in("edx") hi, inlateout("eax") lo => q, lateout("edx") r, options(pure, nomem, nostack));
        }
        (q, r)
    }
    #[inline(never)]
    fn more(mut x: u64, p: *mut u64) -> (u64, u64, u64) {
        let (out, keep);
        unsafe {
            asm!("lock not qword ptr [{p}]", p = in(reg) p, options(nostack, preserves_flags));
            asm!("addq ${k}, {x}", x = inout(reg) x, k = const 17, options(att_syntax, pure, nomem, nostack));
            // Explicit RDI overlaps the wrapper's incoming buffer pointer;
            // R12 is callee saved and must survive the wrapper call.
            asm!("mov rdi, {x}", "mov r12, 91", "2:", "sub r12, 1", "jnz 2b", "mov {keep}, 29",
                x = in(reg) x, keep = out(reg) keep, out("rdi") out, out("r12") _, options(nomem, nostack));
        }
        (x, out, keep)
    }
    #[inline(never)]
    fn vector_and_byte(x: f64, y: f64, b: u8) -> (f64, u8) {
        let mut x = x;
        let out: u8;
        unsafe {
            asm!("addsd {x}, {y}", x = inout(xmm_reg) x, y = in(xmm_reg) y, options(pure, nomem, nostack));
            asm!("mov {out}, {b}", "not {out}", out = out(reg_byte) out, b = in(reg_byte) b, options(pure, nomem, nostack));
        }
        (x, out)
    }
    #[cfg(not(windows))]
    #[unsafe(naked)]
    extern "C" fn naked_inc(x: u64) -> u64 {
        std::arch::naked_asm!("mov rax, rdi", "add rax, 1", "ret");
    }
    #[cfg(windows)]
    #[unsafe(naked)]
    extern "C" fn naked_inc(x: u64) -> u64 {
        std::arch::naked_asm!("mov rax, rcx", "add rax, 1", "ret");
    }
    #[cfg(not(windows))]
    #[unsafe(naked)]
    extern "C" fn naked_inc_att(x: u64) -> u64 {
        std::arch::naked_asm!("movq %rdi, %rax", "addq $2, %rax", "ret", options(att_syntax));
    }
    #[cfg(windows)]
    #[unsafe(naked)]
    extern "C" fn naked_inc_att(x: u64) -> u64 {
        std::arch::naked_asm!("movq %rcx, %rax", "addq $2, %rax", "ret", options(att_syntax));
    }
    pub fn run() {
        let mut state = 0x123456789abcdefu64;
        let mut sum = 0u64;
        for d in [1, 2, 3, 7, 0xffffffff, 1 << 63, u64::MAX] {
            for _ in 0..64 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let hi = state % d;
                let lo = state.rotate_left(29);
                let (q, r) = wide64(black_box(hi), black_box(lo), black_box(d));
                let n = ((hi as u128) << 64) | lo as u128;
                assert_eq!((q, r), ((n / d as u128) as u64, (n % d as u128) as u64));
                sum = sum.wrapping_add(q ^ r);
                let d32 = (d as u32) | 1;
                let hi32 = hi as u32 % d32;
                let lo32 = lo as u32;
                let (q, r) = wide32(black_box(hi32), black_box(lo32), black_box(d32));
                let n = ((hi32 as u64) << 32) | lo32 as u64;
                assert_eq!((q, r), ((n / d32 as u64) as u32, (n % d32 as u64) as u32));
                sum = sum.wrapping_add((q ^ r) as u64);
            }
        }
        assert_eq!(
            vector_and_byte(black_box(2.5), black_box(3.75), black_box(0x5a)),
            (6.25, 0xa5)
        );
        let mut m = 0x123456789abcdefu64;
        let r = more(black_box(42), black_box(&mut m));
        assert_eq!(m, !0x123456789abcdefu64);
        assert_eq!(r, (59, 59, 29));
        assert_eq!(naked_inc(black_box(41)), 42);
        assert_eq!(naked_inc_att(black_box(40)), 42);
        println!("{sum:016x} {r:?} {m:016x}");
    }
}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
