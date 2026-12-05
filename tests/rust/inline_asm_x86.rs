// x86 inline assembly: implicit registers, modifiers, memory, labels and
// output/input overlap. Compile with LLVM and Forge and compare stdout.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::asm, hint::black_box};
    #[cfg(target_vendor = "apple")]
    core::arch::global_asm!(".globl _forge_ga_value", "_forge_ga_value:", "mov eax, 77", "ret");
    #[cfg(not(target_vendor = "apple"))]
    core::arch::global_asm!(".globl forge_ga_value", "forge_ga_value:", "mov eax, 77", "ret");
    unsafe extern "C" {
        fn forge_ga_value() -> u32;
    }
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
    #[inline(never)]
    extern "C" fn add_scaled(a: f64, b: f64) -> f64 {
        a * 2.0 + b
    }
    #[inline(never)]
    fn clobber_abi_brotli_style(seed: u64, stride: u64) -> (u64, u64, [u64; 8]) {
        let mut rax = seed;
        let rdx: u64;
        let mut r8 = seed.wrapping_add(1);
        let mut r9 = seed.wrapping_add(2);
        let mut r10 = seed.wrapping_add(3);
        let mut r11 = seed.wrapping_add(4);
        let mut r12 = seed.wrapping_add(5);
        let mut r13 = seed.wrapping_add(6);
        let mut r14 = seed.wrapping_add(7);
        let mut r15 = seed.wrapping_add(8);
        unsafe {
            asm!(
                "mov rcx, {iters}",
                "xor edx, edx",
                "jmp 2f",
                ".p2align 4",
                "2:",
                ".rept 7",
                "add rax, rdi",
                ".endr",
                "add rdx, rsi",
                "add r8, 1",
                "add r9, 2",
                "add r10, 3",
                "add r11, 4",
                "add r12, 5",
                "add r13, 6",
                "add r14, 7",
                "add r15, 8",
                "sub rcx, 1",
                "jz 4f",
                "jmp 2b",
                "4:",
                iters = const 3usize,
                in("rdi") stride,
                in("rsi") stride.wrapping_mul(3),
                inout("rax") rax,
                out("rcx") _,
                out("rdx") rdx,
                inout("r8") r8,
                inout("r9") r9,
                inout("r10") r10,
                inout("r11") r11,
                inout("r12") r12,
                inout("r13") r13,
                inout("r14") r14,
                inout("r15") r15,
                clobber_abi("C"),
            );
        }
        (rax, rdx, [r8, r9, r10, r11, r12, r13, r14, r15])
    }
    #[inline(never)]
    fn clobber_abi_xmm(a: f64, b: f64) -> (f64, f64) {
        let sum: f64;
        let called: f64;
        unsafe {
            // `in(xmm_reg)` alongside `clobber_abi("C")` exercises phase-aware
            // register allocation when all xmm0..15 have late ABI clobbers.
            asm!(
                "movsd xmm0, {a}",
                "addsd xmm0, {b}",
                a = in(xmm_reg) a,
                b = in(xmm_reg) b,
                out("xmm0") sum,
                clobber_abi("C"),
            );
            #[cfg(not(windows))]
            asm!(
                "call {f}",
                f = sym add_scaled,
                in("xmm0") a,
                in("xmm1") b,
                lateout("xmm0") called,
                clobber_abi("C"),
            );
            #[cfg(windows)]
            asm!(
                "sub rsp, 32",
                "call {f}",
                "add rsp, 32",
                f = sym add_scaled,
                in("xmm0") a,
                in("xmm1") b,
                lateout("xmm0") called,
                clobber_abi("C"),
            );
        }
        (sum, called)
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
        assert_eq!(unsafe { forge_ga_value() }, 77);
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
        let (b_rax, b_rdx, b_hi) = clobber_abi_brotli_style(black_box(100), black_box(5));
        assert_eq!(b_rax, 100 + 3 * 7 * 5);
        assert_eq!(b_rdx, 3 * 15);
        assert_eq!(b_hi, [104, 108, 112, 116, 120, 124, 128, 132]);
        let (x_sum, x_called) = clobber_abi_xmm(black_box(1.5), black_box(4.25));
        assert_eq!((x_sum, x_called), (5.75, 7.25));
        assert_eq!(naked_inc(black_box(41)), 42);
        assert_eq!(naked_inc_att(black_box(40)), 42);
        println!("{sum:016x} {r:?} {m:016x} {b_rax} {b_rdx} {b_hi:?} {x_sum} {x_called}");
    }
}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
