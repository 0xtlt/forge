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
    #[inline(never)]
    fn scratch_regs_all_modes(a: u64, b: u64, x: f64, y: f64, v: [i32; 4], mem: &mut [u64; 2]) -> (u64, u64, f64, [i32; 4], u64, [i32; 4]) {
        use std::{arch::x86_64::__m128i, mem::transmute};
        let mut r11_io = a;
        let r11_out: u64;
        let mut x15_io = x;
        let x15_out: __m128i;
        let v_in: __m128i = unsafe { transmute(v) };
        unsafe {
            // Explicit r11 and xmm15 in/out/inout/lateout + memory operand through [r11].
            asm!(
                "add qword ptr [r11 + 8], {b}",
                "addsd xmm15, {y}",
                in("r11") mem.as_mut_ptr(),
                b = in(reg) b,
                inout("xmm15") x15_io,
                y = in(xmm_reg) y,
                options(nostack),
            );
            asm!(
                "xor r11, {b}",
                "add r11, qword ptr [{p}]",
                "paddd xmm15, {v}",
                inout("r11") r11_io,
                b = in(reg) b,
                p = in(reg) mem.as_ptr(),
                in("xmm15") v_in,
                v = in(xmm_reg) v_in,
                lateout("xmm15") x15_out,
                options(readonly, nostack),
            );
            asm!(
                "mov r11, {a}",
                "imul r11, 3",
                a = in(reg) a,
                out("r11") r11_out,
                out("xmm15") _,
                options(pure, nomem, nostack),
            );
        }
        // All 14 allocatable GPRs simultaneously (forces reg pool to allocate r11).
        let (mut g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13): (u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64) =
            (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, a);
        unsafe {
            asm!(
                "add {g0}, {g1}", "add {g0}, {g2}", "add {g0}, {g3}", "add {g0}, {g4}",
                "add {g0}, {g5}", "add {g0}, {g6}", "add {g0}, {g7}", "add {g0}, {g8}",
                "add {g0}, {g9}", "add {g0}, {g10}", "add {g0}, {g11}", "add {g0}, {g12}",
                "add {g0}, {g13}",
                g0 = inout(reg) g0, g1 = in(reg) g1, g2 = in(reg) g2, g3 = in(reg) g3,
                g4 = in(reg) g4, g5 = in(reg) g5, g6 = in(reg) g6, g7 = in(reg) g7,
                g8 = in(reg) g8, g9 = in(reg) g9, g10 = in(reg) g10, g11 = in(reg) g11,
                g12 = in(reg) g12, g13 = in(reg) g13,
                options(pure, nomem, nostack),
            );
        }
        // All 16 XMM registers simultaneously (forces xmm_reg pool to allocate xmm15).
        let xs: [__m128i; 16] = std::array::from_fn(|i| unsafe { transmute([i as i32 + 1; 4]) });
        let mut acc = xs[0];
        unsafe {
            asm!(
                "paddd {x0}, {x1}", "paddd {x0}, {x2}", "paddd {x0}, {x3}", "paddd {x0}, {x4}",
                "paddd {x0}, {x5}", "paddd {x0}, {x6}", "paddd {x0}, {x7}", "paddd {x0}, {x8}",
                "paddd {x0}, {x9}", "paddd {x0}, {x10}", "paddd {x0}, {x11}", "paddd {x0}, {x12}",
                "paddd {x0}, {x13}", "paddd {x0}, {x14}", "paddd {x0}, {x15}",
                x0 = inout(xmm_reg) acc, x1 = in(xmm_reg) xs[1], x2 = in(xmm_reg) xs[2], x3 = in(xmm_reg) xs[3],
                x4 = in(xmm_reg) xs[4], x5 = in(xmm_reg) xs[5], x6 = in(xmm_reg) xs[6], x7 = in(xmm_reg) xs[7],
                x8 = in(xmm_reg) xs[8], x9 = in(xmm_reg) xs[9], x10 = in(xmm_reg) xs[10], x11 = in(xmm_reg) xs[11],
                x12 = in(xmm_reg) xs[12], x13 = in(xmm_reg) xs[13], x14 = in(xmm_reg) xs[14], x15 = in(xmm_reg) xs[15],
                options(pure, nomem, nostack),
            );
        }
        (r11_io, r11_out, x15_io, unsafe { transmute(x15_out) }, g0, unsafe { transmute(acc) })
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
    /// Negative `const` operands of every width are written as negative
    /// numbers: an `i32` -2 is not 4294967294, which `add` would reject.
    #[inline(never)]
    fn negative_consts(x: i64) -> (i64, i64, i64, i64) {
        let (a, b, c);
        let mut d = x;
        unsafe {
            asm!("mov {0}, {1}", out(reg) a, const -2i32, options(pure, nomem, nostack));
            asm!("mov {0}, {1}", out(reg) b, const -1i8, options(pure, nomem, nostack));
            asm!("mov {0}, {1}", out(reg) c, const -300i16, options(pure, nomem, nostack));
            asm!("add {0}, {1}", inout(reg) d, const -2i32, options(pure, nomem, nostack));
        }
        (a, b, c, d)
    }
    pub fn run() {
        assert_eq!(negative_consts(black_box(10)), (-2, -1, -300, 8));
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
        let mut smem = black_box([19u64, 100u64]);
        let sr = scratch_regs_all_modes(black_box(42), black_box(7), black_box(1.5), black_box(2.25), black_box([10, -20, 30, -40]), &mut smem);
        assert_eq!(smem, [19, 107]);
        assert_eq!(sr, ((42 ^ 7) + 19, 126, 3.75, [20, -40, 60, -80], 91 + 42, [136; 4]));
        if hw_has_avx2() {
            let avx = unsafe { run_avx2_ymm() };
            println!("{sum:016x} {r:?} {m:016x} {b_rax} {b_rdx} {b_hi:?} {x_sum} {x_called} {sr:?} {smem:?} {avx:?}");
        } else {
            println!("{sum:016x} {r:?} {m:016x} {b_rax} {b_rdx} {b_hi:?} {x_sum} {x_called} {sr:?} {smem:?}");
        }
    }

    fn hw_has_avx2() -> bool {
        use std::arch::x86_64::{__cpuid, __cpuid_count};
        let ecx1 = __cpuid(1).ecx;
        let ebx7 = __cpuid_count(7, 0).ebx;
        // OSXSAVE (ECX bit 27), AVX (ECX bit 28), and AVX2 (leaf 7 EBX bit 5).
        if (ecx1 & (1 << 27)) == 0 || (ecx1 & (1 << 28)) == 0 || (ebx7 & (1 << 5)) == 0 {
            return false;
        }
        let xcr0: u32;
        unsafe {
            asm!(
                "xgetbv",
                in("ecx") 0u32,
                lateout("eax") xcr0,
                lateout("edx") _,
                options(nomem, nostack, preserves_flags),
            );
        }
        (xcr0 & 0b110) == 0b110
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn ymm_add256(a: [i32; 8], b: [i32; 8]) -> [i32; 8] {
        use std::{arch::x86_64::__m256i, mem::transmute};
        unsafe {
            let mut x: __m256i = transmute(a);
            let y: __m256i = transmute(b);
            asm!("vpaddd {x}, {x}, {y}", x = inout(ymm_reg) x, y = in(ymm_reg) y, options(pure, nomem, nostack));
            transmute(x)
        }
    }
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn ymm_att_sub256(a: [i32; 8], b: [i32; 8]) -> [i32; 8] {
        use std::{arch::x86_64::__m256i, mem::transmute};
        unsafe {
            let x: __m256i = transmute(a);
            let y: __m256i = transmute(b);
            let r: __m256i;
            asm!("vpsubd {y}, {x}, {r}", x = in(ymm_reg) x, y = in(ymm_reg) y, r = lateout(ymm_reg) r, options(att_syntax, pure, nomem, nostack));
            transmute(r)
        }
    }
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn ymm_scalar_and_explicit(a: f64, b: f64, v: [f32; 8]) -> (f64, [f32; 8]) {
        use std::{arch::x86_64::__m256, mem::transmute};
        let mut x = a;
        unsafe {
            asm!("vaddsd {x:x}, {x:x}, {y:x}", x = inout(ymm_reg) x, y = in(ymm_reg) b, options(pure, nomem, nostack));
            let va: __m256 = transmute(v);
            let vr: __m256;
            asm!("vmulps ymm4, ymm3, ymm3", in("ymm3") va, lateout("ymm4") vr, options(pure, nomem, nostack));
            (x, transmute(vr))
        }
    }
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn ymm_clobber_abi_and_128(a: [i32; 8], b: [i32; 8], c: [i32; 4]) -> ([i32; 8], [i32; 4]) {
        use std::{arch::x86_64::{__m128i, __m256i}, mem::transmute};
        unsafe {
            let va: __m256i = transmute(a);
            let vb: __m256i = transmute(b);
            let vr: __m256i;
            asm!("vpaddd ymm0, {a}, {b}", a = in(ymm_reg) va, b = in(ymm_reg) vb, out("ymm0") vr, clobber_abi("C"));
            let x128: __m128i = transmute(c);
            let r128: __m128i;
            asm!("vpaddd {r:x}, {x:x}, {x:x}", x = in(ymm_reg) x128, r = lateout(ymm_reg) r128, options(pure, nomem, nostack));
            (transmute(vr), transmute(r128))
        }
    }
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn ymm_pressure_and_mixed(v: [[i32; 8]; 16], p: &[i32; 16], k: u64) -> ([i32; 8], [i32; 8], u64, usize) {
        use std::{arch::x86_64::__m256i, mem::transmute};
        unsafe {
            let m: [__m256i; 16] = transmute(v);
            let (mut a0, mut a1, mut a2, mut a3) = (m[0], m[1], m[2], m[3]);
            let (mut a4, mut a5, mut a6, mut a7) = (m[4], m[5], m[6], m[7]);
            asm!(
                "vpaddd {a0}, {a0}, {b0}", "vpaddd {a1}, {a1}, {b1}", "vpaddd {a2}, {a2}, {b2}", "vpaddd {a3}, {a3}, {b3}",
                "vpaddd {a4}, {a4}, {b4}", "vpaddd {a5}, {a5}, {b5}", "vpaddd {a6}, {a6}, {b6}", "vpaddd {a7}, {a7}, {b7}",
                "vpaddd {a0}, {a0}, {a1}", "vpaddd {a2}, {a2}, {a3}", "vpaddd {a4}, {a4}, {a5}", "vpaddd {a6}, {a6}, {a7}",
                "vpaddd {a0}, {a0}, {a2}", "vpaddd {a4}, {a4}, {a6}", "vpaddd {a0}, {a0}, {a4}",
                a0 = inout(ymm_reg) a0, a1 = inout(ymm_reg) a1, a2 = inout(ymm_reg) a2, a3 = inout(ymm_reg) a3,
                a4 = inout(ymm_reg) a4, a5 = inout(ymm_reg) a5, a6 = inout(ymm_reg) a6, a7 = inout(ymm_reg) a7,
                b0 = in(ymm_reg) m[8], b1 = in(ymm_reg) m[9], b2 = in(ymm_reg) m[10], b3 = in(ymm_reg) m[11],
                b4 = in(ymm_reg) m[12], b5 = in(ymm_reg) m[13], b6 = in(ymm_reg) m[14], b7 = in(ymm_reg) m[15],
                options(pure, nomem, nostack),
            );
            let _ = (a1, a2, a3, a4, a5, a6, a7);
            let loaded: __m256i;
            let n2: u64;
            let pend: *const i32;
            asm!(
                "vmovdqu {v}, [rdi + 32]",
                "add rdi, 4",
                "mov r13, {k}",
                "lea {n2}, [r13 + 1]",
                v = out(ymm_reg) loaded,
                inout("rdi") p.as_ptr() => pend,
                k = in(reg) k,
                n2 = out(reg) n2,
                out("r13") _,
                options(readonly, nostack),
            );
            (transmute(a0), transmute(loaded), n2, pend as usize - p.as_ptr() as usize)
        }
    }
    #[target_feature(enable = "avx2")]
    unsafe fn run_avx2_ymm() -> ([i32; 8], [i32; 8], f64, [f32; 8], [i32; 8], [i32; 4], [i32; 8], [i32; 8], u64, usize) {
        let a = black_box([1, 2, 3, 4, 5, 6, 7, 8]);
        let b = black_box([10, 20, 30, 40, 50, 60, 70, 80]);
        let add = unsafe { ymm_add256(a, b) };
        let sub = unsafe { ymm_att_sub256(a, b) };
        let (sc, sq) = unsafe { ymm_scalar_and_explicit(black_box(1.25), black_box(2.5), black_box([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])) };
        let (ca, x128) = unsafe { ymm_clobber_abi_and_128(a, b, black_box([1, -2, 3, 100])) };
        let m: [[i32; 8]; 16] = black_box(std::array::from_fn(|i| std::array::from_fn(|j| (i * 8 + j) as i32)));
        let arr: [i32; 16] = black_box(std::array::from_fn(|i| i as i32 * 3));
        let (pr, ld, n2, off) = unsafe { ymm_pressure_and_mixed(m, &arr, black_box(41)) };
        assert_eq!(add, [11, 22, 33, 44, 55, 66, 77, 88]);
        assert_eq!(sub, [-9, -18, -27, -36, -45, -54, -63, -72]);
        assert_eq!(sc, 3.75);
        assert_eq!(sq, [1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 49.0, 64.0]);
        assert_eq!(ca, add);
        assert_eq!(x128, [2, -4, 6, 200]);
        assert_eq!((n2, off), (42, 4));
        (add, sub, sc, sq, ca, x128, pr, ld, n2, off)
    }
}

// GNU as splits unquoted macro arguments at spaces (#1318).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod macro_args {
    #[repr(C, align(16))]
    struct Tables {
        pad: [u8; 16],
        constants: [[u8; 16]; 5],
    }
    static TABLES: Tables = Tables { pad: [0; 16], constants: [[1; 16], [2; 16], [3; 16], [4; 16], [5; 16]] };

    #[unsafe(naked)]
    unsafe extern "sysv64" fn fold() -> u64 {
        core::arch::naked_asm!(
            ".macro add_round offset",
            "pxor xmm0, xmmword ptr [rax + \\offset]",
            ".endm",
            "lea rax, [rip + {tables}]",
            "pxor xmm0, xmm0",
            "add_round {constants}",
            ".irp round, 1, 2, 3, 4",
            "add_round {constants} + 16 * \\round",
            ".endr",
            "movq rax, xmm0",
            "ret",
            ".purgem add_round",
            tables = sym TABLES,
            constants = const core::mem::offset_of!(Tables, constants),
        );
    }

    core::arch::global_asm!(
        ".macro outer n",
        "pair \\n + 1, \\n * 2 - 3",
        ".endm",
        ".macro pair a:req, b",
        "mov eax, \\a",
        "add eax, \\b",
        ".endm",
        ".globl forge_pair",
        "forge_pair: outer 7",
        "ret",
        ".purgem outer",
        ".purgem pair",
        // Check the actual bindings when defaults can hide a split.
        ".pushsection .rodata",
        ".balign 4",
        ".globl forge_macro_words",
        "forge_macro_words:",
        ".macro words a, b=0",
        ".long \\a, \\b",
        ".endm",
        "words 6 * 7",
        "words 16 -4",
        "words 8 /* note */ - 2",
        "words 8 /* note */ + 2",
        ".purgem words",
        // '%' alone is the second argument.
        ".macro trip a, b=0, c=0",
        ".long \\a, \\c",
        ".endm",
        "trip 34 % 5",
        ".purgem trip",
        ".popsection",
    );
    unsafe extern "C" {
        fn forge_pair() -> u32;
        static forge_macro_words: [i32; 10];
    }

    pub fn run() {
        let value: u32;
        unsafe {
            assert_eq!(fold(), 0x0101010101010101);
            assert_eq!(forge_pair(), 19);
            assert_eq!(forge_macro_words, [42, 0, 12, 0, 8, -2, 8, 2, 34, 5]);
            // Reading rip requires in-place assembly. With three parameters
            // GAS can silently bind 6, * and 7 separately.
            core::arch::asm!(
                "lea rdx, [rip]",
                ".macro value x, y=0, z=0",
                "mov eax, \\x",
                ".endm",
                "value 6 * 7",
                ".purgem value",
                out("rdx") _, out("eax") value,
                options(nostack, nomem),
            );
        }
        assert_eq!(value, 42);
    }
}

fn main() {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    macro_args::run();
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
