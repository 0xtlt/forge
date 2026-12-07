// x86-64 `asm!` runs in its own function: rsp, rbp and rip are the function's, symbols resolve, registers survive.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::asm, hint::black_box};

    static VALUE: u64 = 0x5eed_f00d;

    #[inline(never)]
    fn stack_and_frame() -> (usize, usize, usize, usize) {
        let marker = [7u8; 16];
        let (pc, sp, fp): (usize, usize, usize);
        // Sunrise's heap sampler seeds its unwinder with this template.
        unsafe { asm!("lea {}, [rip]", "mov {}, rsp", "mov {}, rbp", out(reg) pc, out(reg) sp, out(reg) fp, options(nomem, nostack, preserves_flags)) };
        let local = black_box(&marker) as *const u8 as usize;
        black_box(&marker);
        (pc, sp, fp, local)
    }

    #[inline(never)]
    fn frame_pointer() -> usize {
        let fp: usize;
        unsafe { asm!("mov {}, rbp", out(reg) fp, options(nomem, nostack, preserves_flags)) };
        fp
    }

    #[inline(never)]
    fn here() -> usize {
        let pc: usize;
        unsafe { asm!("lea {}, [rip]", out(reg) pc, options(nomem, nostack, preserves_flags)) };
        pc
    }

    #[inline(never)]
    fn value_address() -> (usize, u64) {
        let (a, v): (usize, u64);
        unsafe {
            asm!("lea {}, [rip + {value}]", out(reg) a, value = sym VALUE, options(nomem, nostack, preserves_flags));
            asm!("mov {}, qword ptr [rip + {value}]", out(reg) v, value = sym VALUE, options(readonly, nostack, preserves_flags));
        }
        (a, v)
    }

    extern "C" fn callee(x: u64) -> u64 {
        x * 3 + 1
    }

    #[inline(never)]
    fn calls(x: u64) -> u64 {
        let r: u64;
        unsafe { asm!("call {f}", f = sym callee, inlateout("rdi") x => _, out("rax") r, clobber_abi("C")) };
        r
    }

    #[inline(never)]
    fn arith(a: u64, b: u64) -> (u64, u64, u64) {
        let (x, l): (u64, u64);
        let mut io = a;
        unsafe {
            asm!("add {io}, {b}", io = inout(reg) io, b = in(reg) b, options(pure, nomem, nostack));
            asm!("mov {x}, {a}", "xor {x}, {b}", x = out(reg) x, a = in(reg) a, b = in(reg) b, options(pure, nomem, nostack));
            asm!("lea {l}, [{a} + {b}*2]", l = lateout(reg) l, a = in(reg) a, b = in(reg) b, options(pure, nomem, nostack, preserves_flags));
        }
        (io, x, l)
    }

    #[inline(never)]
    fn timestamp() -> u64 {
        let (lo, hi): (u32, u32);
        unsafe {
            asm!("pause", options(nomem, nostack, preserves_flags));
            asm!("lfence", options(nostack, preserves_flags));
            asm!("rdtsc", out("eax") lo, out("edx") hi, options(nomem, nostack));
            asm!("mfence", "sfence", "nop", options(nostack, preserves_flags));
        }
        (hi as u64) << 32 | lo as u64
    }

    #[inline(never)]
    fn scrub_caller_saved(a: u64, b: u64, c: u64) -> u64 {
        unsafe {
            asm!("xor eax, eax", "xor ecx, ecx", "xor edx, edx", "xor esi, esi", "xor edi, edi", "xor r8d, r8d",
                 "xor r9d, r9d", "xor r10d, r10d", "xor r11d, r11d", "pxor xmm0, xmm0", "pxor xmm15, xmm15",
                 clobber_abi("C"), options(nomem, nostack))
        };
        a.wrapping_mul(3) ^ b.rotate_left(7) ^ c
    }

    #[inline(never)]
    fn scrub_callee_saved(x: u64) -> u64 {
        unsafe {
            asm!("mov r12, -1", "mov r13, -1", "mov r14, -1", "mov r15, -1",
                 out("r12") _, out("r13") _, out("r14") _, out("r15") _, options(nomem, nostack))
        };
        x + 1
    }

    #[inline(never)]
    fn pushes(x: u64) -> u64 {
        let r: u64;
        unsafe { asm!("push {x}", "pop {r}", x = in(reg) x, r = out(reg) r) };
        r
    }

    #[inline(never)]
    fn outlined() -> u64 {
        let r: u64;
        // Data in another section keeps this template in an out-of-line wrapper.
        #[cfg(target_vendor = "apple")]
        unsafe { asm!(".pushsection __TEXT,__const", ".byte 1", ".popsection", "mov {r}, 42", r = out(reg) r, options(nomem, nostack)) };
        #[cfg(not(target_vendor = "apple"))]
        unsafe { asm!(".pushsection .rodata", ".byte 1", ".popsection", "mov {r}, 42", r = out(reg) r, options(nomem, nostack)) };
        r
    }

    /// `lea {}, [rip]` is 7 bytes for any 64-bit register: these return the address of the `lea`.
    #[inline(never)]
    fn aligned_rip() -> [usize; 4] {
        let (a, b, c, d): (usize, usize, usize, usize);
        unsafe {
            asm!("nop", ".p2align 5", "lea {}, [rip]", out(reg) a, options(nomem, nostack, preserves_flags));
            asm!("nop", "nop", ".balign 16", "lea {}, [rip]", out(reg) b, options(nomem, nostack, preserves_flags));
            // `.align` counts bytes in ELF and a power of two in Mach-O.
            #[cfg(target_vendor = "apple")]
            asm!("nop", ".align 3", "lea {}, [rip]", out(reg) c, options(nomem, nostack, preserves_flags));
            #[cfg(not(target_vendor = "apple"))]
            asm!("nop", ".align 8", "lea {}, [rip]", out(reg) c, options(nomem, nostack, preserves_flags));
            // `max_skip` 8: the `lea` is at a multiple of 64, or right after the `nop` when that would
            // take more than 8 bytes of padding (Forge starts the block at 64 k: 63 bytes).
            asm!("nop", ".p2align 6, , 8", "lea {}, [rip]", out(reg) d, options(nomem, nostack, preserves_flags));
        }
        [a - 7, b - 7, c - 7, d - 7]
    }

    /// rsp and rbp read by an aligned template are still the function's.
    #[inline(never)]
    fn aligned_frame() -> (usize, usize, usize) {
        let marker = [9u8; 16];
        let (sp, fp): (usize, usize);
        unsafe { asm!(".p2align 4", "mov {}, rsp", "mov {}, rbp", out(reg) sp, out(reg) fp, options(nomem, nostack, preserves_flags)) };
        let local = black_box(&marker) as *const u8 as usize;
        black_box(&marker);
        (sp, fp, local)
    }

    /// A loop inside the template across `.p2align 4`, a jump over `.balign 16, 0xcc`, and a
    /// label after it whose address must be aligned: `3 n + (address & 15)`.
    #[inline(always)]
    fn aligned_loop(n: u64) -> u64 {
        let r: u64;
        unsafe {
            asm!(
                "xor eax, eax",
                ".p2align 4, , 15",
                "2:",
                "add rax, 3",
                "dec {n}",
                "jnz 2b",
                "jmp 3f",
                ".balign 16, 0xcc",
                "3:",
                "lea {t}, [rip + 3b]",
                "and {t}, 15",
                "add rax, {t}",
                n = inout(reg) n => _,
                t = out(reg) _,
                out("rax") r,
                options(nomem, nostack),
            )
        };
        r
    }

    /// Outer branches cross the aligned blocks of `aligned_loop` in both directions.
    #[inline(never)]
    fn outer_loop(rounds: u64) -> u64 {
        let mut acc = 0u64;
        for i in 0..rounds {
            if black_box(i) % 3 == 1 {
                continue;
            }
            acc = acc.wrapping_add(aligned_loop(black_box(i + 1)));
        }
        acc
    }

    /// r11 and xmm15 operands around an aligned block that reads rip.
    #[inline(never)]
    fn aligned_r11_xmm15(a: u64, x: f64) -> (usize, u64, f64) {
        let pc: usize;
        let mut r11 = a;
        let mut x15 = x;
        unsafe {
            asm!(
                "add r11, 5",
                ".p2align 5",
                "lea {pc}, [rip]",
                "addsd xmm15, xmm15",
                pc = out(reg) pc,
                inout("r11") r11,
                inout("xmm15") x15,
                options(nomem, nostack),
            )
        };
        (pc - 7, r11, x15)
    }

    /// The shape of Bun's Highway zstd checksum: `.irp` rounds, `.p2align 5` before the loop and
    /// `.p2align 5, , 9` inside it, r8 to r11 in and out, `clobber_abi("sysv64")`.
    #[inline(never)]
    fn bun_shaped(words: &[u64; 8], seeds: [u64; 4]) -> [u64; 4] {
        let [mut a, mut b, mut c, mut d] = seeds;
        unsafe {
            asm!(
                ".p2align 5",
                "2:",
                ".irp lane, 8, 9, 10, 11",
                "add r\\lane, [rsi + 8 * (\\lane - 8)]",
                "rol r\\lane, 31",
                ".endr",
                "add rsi, 32",
                ".p2align 5, , 9",
                "cmp rsi, rax",
                "jb 2b",
                in("rax") words.as_ptr_range().end,
                inout("rsi") words.as_ptr() => _,
                inout("r8") a, inout("r9") b, inout("r10") c, inout("r11") d,
                clobber_abi("sysv64"),
                options(nostack),
            )
        };
        [a, b, c, d]
    }

    #[inline(never)]
    fn r11_and_xmm15_inplace(a: u64, b: u64, x: f64, y: f64, z: f32) -> (usize, usize, usize, u64, u64, f64, [i32; 4]) {
        use std::{arch::x86_64::__m128i, mem::transmute};
        let (sp, fp, pc): (usize, usize, usize);
        let mut r11_io = a;
        let r11_late: u64;
        let mut x15_io = x;
        let x15_v: __m128i;
        let mem = [b, b.wrapping_add(11)];
        unsafe {
            // r11 reading rsp/rbp/rip directly in place (would fail if outlined!).
            asm!("mov r11, rsp", out("r11") sp, options(nomem, nostack, preserves_flags));
            asm!("mov r11, rbp", out("r11") fp, options(nomem, nostack, preserves_flags));
            asm!("lea r11, [rip]", out("r11") pc, options(nomem, nostack, preserves_flags));
            // r11 inout + memory load through [r11] + xmm15 inout simultaneously.
            asm!(
                "add r11, qword ptr [{p} + 8]",
                "addsd xmm15, {y}",
                inout("r11") r11_io,
                p = in(reg) mem.as_ptr(),
                inout("xmm15") x15_io,
                y = in(xmm_reg) y,
                options(readonly, nostack),
            );
            // r11 in + lateout with clobbered scratch, and xmm15 f32 in -> v128 lateout.
            asm!(
                "lea r11, [r11 + {b}*2 + 7]",
                "pshufd xmm15, xmm15, 0",
                in("r11") a,
                lateout("r11") r11_late,
                b = in(reg) b,
                in("xmm15") z,
                lateout("xmm15") x15_v,
                options(pure, nomem, nostack),
            );
            // Clobber r11 and xmm15 explicitly while preserving live values.
            asm!("mov r11, -1", "pxor xmm15, xmm15", out("r11") _, out("xmm15") _, options(nomem, nostack));
        }
        (sp, fp, pc, r11_io, r11_late, x15_io, unsafe { transmute(x15_v) })
    }

    pub fn run() {
        let mine: usize;
        unsafe { asm!("mov {}, rbp", out(reg) mine, options(nomem, nostack, preserves_flags)) };
        let (pc, sp, fp, local) = stack_and_frame();
        let start = stack_and_frame as fn() -> (usize, usize, usize, usize) as usize;
        assert!(pc >= start && pc - start < 256, "pc {pc:#x} not in stack_and_frame() at {start:#x}");
        assert!(sp - 128 <= local && local < fp, "sp {sp:#x} local {local:#x} fp {fp:#x} (LLVM may use the red zone)");
        // [rbp] is the caller's rbp: the chain a frame-pointer unwinder walks.
        assert_eq!(unsafe { *(fp as *const usize) }, mine);
        assert_eq!(unsafe { *(frame_pointer() as *const usize) }, mine);
        let pc = here();
        let start = here as fn() -> usize as usize;
        assert!(pc >= start && pc - start < 64, "pc {pc:#x} not in here() at {start:#x}");
        assert_eq!(value_address(), (&VALUE as *const u64 as usize, 0x5eed_f00d));
        assert_eq!(calls(black_box(13)), 40);
        assert_eq!(arith(black_box(40), black_box(2)), (42, 42, 44));
        assert_ne!(timestamp(), 0);
        let (a, b, c) = (black_box(0x1234_5678_9abc_def0u64), black_box(0x0fed_cba9u64), black_box(77u64));
        assert_eq!(scrub_caller_saved(a, b, c), a.wrapping_mul(3) ^ b.rotate_left(7) ^ c);
        let vals: Vec<u64> = (0..8).map(|i| black_box(i * 1000 + 1)).collect();
        let (v0, v1, v2, v3, v4, v5, v6, v7) = (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7]);
        let mut acc = 0;
        for i in 0..4 {
            acc += scrub_callee_saved(black_box(i));
        }
        assert_eq!((v0, v1, v2, v3, v4, v5, v6, v7, acc), (1, 1001, 2001, 3001, 4001, 5001, 6001, 7001, 10));
        assert_eq!(pushes(black_box(0xabcdef)), 0xabcdef);
        assert_eq!(outlined(), 42);
        let [a, b, c, d] = aligned_rip();
        let rip_start = aligned_rip as fn() -> [usize; 4] as usize;
        assert!(a % 32 == 0 && b % 16 == 0 && c % 8 == 0 && (d % 64 == 0 || 64 - d % 64 > 8), "{a:#x} {b:#x} {c:#x} {d:#x}");
        assert!([a, b, c, d].iter().all(|&p| p > rip_start && p - rip_start < 512), "not in aligned_rip() at {rip_start:#x}");
        let (sp, fp, local) = aligned_frame();
        assert!(sp - 128 <= local && local < fp, "sp {sp:#x} local {local:#x} fp {fp:#x}");
        assert_eq!(unsafe { *(fp as *const usize) }, mine);
        assert_eq!(aligned_loop(black_box(14)), 42);
        assert_eq!(outer_loop(black_box(10)), (0..10u64).filter(|i| i % 3 != 1).map(|i| 3 * (i + 1)).sum());
        let (pc, r11, x15) = aligned_r11_xmm15(black_box(37), black_box(1.5));
        assert_eq!((pc % 32, r11, x15), (0, 42, 3.0));
        let words: [u64; 8] = std::array::from_fn(|i| black_box(i as u64 * 0x0101_0101 + 1));
        let mut want = [1u64, 2, 3, 4];
        for chunk in words.chunks(4) {
            for (w, x) in want.iter_mut().zip(chunk) {
                *w = w.wrapping_add(*x).rotate_left(31);
            }
        }
        assert_eq!(bun_shaped(&words, black_box([1, 2, 3, 4])), want);
        let z = black_box(2.5f32);
        let (r11_sp, r11_fp, r11_pc, r11_io, r11_late, x15_io, x15_v) =
            r11_and_xmm15_inplace(black_box(100), black_box(30), black_box(1.25), black_box(4.5), z);
        let r11_start = r11_and_xmm15_inplace as fn(u64, u64, f64, f64, f32) -> (usize, usize, usize, u64, u64, f64, [i32; 4]) as usize;
        assert!(r11_pc >= r11_start && r11_pc - r11_start < 512, "r11 pc {r11_pc:#x} not in fn at {r11_start:#x}");
        assert!(r11_sp <= r11_fp && r11_fp - r11_sp < 4096);
        assert_eq!(unsafe { *(r11_fp as *const usize) }, mine);
        assert_eq!(r11_io, 141);
        assert_eq!(r11_late, 167);
        assert_eq!(x15_io, 5.75);
        assert_eq!(x15_v, [z.to_bits() as i32; 4]);
        println!("inline asm in place: ok");
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
