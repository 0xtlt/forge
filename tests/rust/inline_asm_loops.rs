// Inline assembly on aarch64 that the plugin hands to the system assembler
// as an out-of-line wrapper (crates/rustc_codegen_forge/src/asm.rs): local
// labels and branches, explicit registers, exclusive load/store loops, in
// the style of portable-atomic's 128-bit atomics; `global_asm!` and naked
// functions.
// Output must match LLVM.

#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
mod a64 {
    use std::arch::{asm, global_asm};
    use std::cell::UnsafeCell;
    use std::hint::black_box;

    #[repr(C, align(16))]
    pub struct Atomic128(UnsafeCell<u128>);
    unsafe impl Sync for Atomic128 {}

    fn split(v: u128) -> (u64, u64) {
        (v as u64, (v >> 64) as u64)
    }
    fn join(lo: u64, hi: u64) -> u128 {
        (lo as u128) | ((hi as u128) << 64)
    }

    impl Atomic128 {
        pub const fn new(v: u128) -> Self {
            Atomic128(UnsafeCell::new(v))
        }

        // ldxp/stxp loop with a backward branch to a numeric label.
        #[inline(never)]
        pub fn load(&self) -> u128 {
            let (lo, hi): (u64, u64);
            unsafe {
                asm!(
                    "2:",
                        "ldaxp {out_lo}, {out_hi}, [{src}]",
                        "stlxp {r:w}, {out_lo}, {out_hi}, [{src}]",
                        "cbnz {r:w}, 2b",
                    src = in(reg) self.0.get(),
                    out_lo = out(reg) lo,
                    out_hi = out(reg) hi,
                    r = out(reg) _,
                    options(nostack, preserves_flags),
                );
            }
            join(lo, hi)
        }

        #[inline(never)]
        pub fn swap(&self, new: u128) -> u128 {
            let (new_lo, new_hi) = split(new);
            let (lo, hi): (u64, u64);
            unsafe {
                asm!(
                    "2:",
                        "ldaxp {prev_lo}, {prev_hi}, [{dst}]",
                        "stlxp {r:w}, {new_lo}, {new_hi}, [{dst}]",
                        "cbnz {r:w}, 2b",
                    dst = in(reg) self.0.get(),
                    new_lo = in(reg) new_lo,
                    new_hi = in(reg) new_hi,
                    prev_lo = out(reg) lo,
                    prev_hi = out(reg) hi,
                    r = out(reg) _,
                    options(nostack, preserves_flags),
                );
            }
            join(lo, hi)
        }

        // Forward and backward branches, three labels, flags.
        #[inline(never)]
        pub fn compare_exchange(&self, old: u128, new: u128) -> Result<u128, u128> {
            let (old_lo, old_hi) = split(old);
            let (new_lo, new_hi) = split(new);
            let (lo, hi): (u64, u64);
            let mut r: i32;
            unsafe {
                asm!(
                    "2:",
                        "ldaxp {out_lo}, {out_hi}, [{dst}]",
                        "cmp {out_lo}, {old_lo}",
                        "cset {r:w}, ne",
                        "cmp {out_hi}, {old_hi}",
                        "cinc {r:w}, {r:w}, ne",
                        "cbz {r:w}, 3f",
                        "stlxp {r:w}, {out_lo}, {out_hi}, [{dst}]",
                        "cbnz {r:w}, 2b",
                        "mov {r:w}, #1",
                        "b 4f",
                    "3:",
                        "stlxp {r:w}, {new_lo}, {new_hi}, [{dst}]",
                        "cbnz {r:w}, 2b",
                    "4:",
                    dst = in(reg) self.0.get(),
                    old_lo = in(reg) old_lo,
                    old_hi = in(reg) old_hi,
                    new_lo = in(reg) new_lo,
                    new_hi = in(reg) new_hi,
                    out_lo = out(reg) lo,
                    out_hi = out(reg) hi,
                    r = out(reg) r,
                    options(nostack),
                );
            }
            if r == 0 { Ok(join(lo, hi)) } else { Err(join(lo, hi)) }
        }

        // casp: explicit register pairs.
        #[inline(never)]
        pub fn compare_exchange_casp(&self, old: u128, new: u128) -> Result<u128, u128> {
            let (old_lo, old_hi) = split(old);
            let (new_lo, new_hi) = split(new);
            let (lo, hi): (u64, u64);
            unsafe {
                asm!(
                    "caspal x6, x7, x4, x5, [{dst}]",
                    dst = in(reg) self.0.get(),
                    inout("x6") old_lo => lo,
                    inout("x7") old_hi => hi,
                    in("x4") new_lo,
                    in("x5") new_hi,
                    options(nostack, preserves_flags),
                );
            }
            let prev = join(lo, hi);
            if prev == old { Ok(prev) } else { Err(prev) }
        }

        #[inline(never)]
        pub fn fetch_add(&self, val: u128) -> u128 {
            let (val_lo, val_hi) = split(val);
            let (lo, hi): (u64, u64);
            unsafe {
                asm!(
                    "2:",
                        "ldaxp {prev_lo}, {prev_hi}, [{dst}]",
                        "adds {new_lo}, {prev_lo}, {val_lo}",
                        "adc {new_hi}, {prev_hi}, {val_hi}",
                        "stlxp {r:w}, {new_lo}, {new_hi}, [{dst}]",
                        "cbnz {r:w}, 2b",
                    dst = in(reg) self.0.get(),
                    val_lo = in(reg) val_lo,
                    val_hi = in(reg) val_hi,
                    prev_lo = out(reg) lo,
                    prev_hi = out(reg) hi,
                    new_lo = out(reg) _,
                    new_hi = out(reg) _,
                    r = out(reg) _,
                    options(nostack),
                );
            }
            join(lo, hi)
        }
    }

    // Explicit inputs and outputs, x0 both ways, a callee-saved register,
    // the C clobbers.
    #[inline(never)]
    fn explicit(a: u64, b: u64, c: u64) -> (u64, u64, u64) {
        let (x, y, z): (u64, u64, u64);
        unsafe {
            asm!(
                "add x0, x0, x4",
                "mul x9, x0, x20",
                "sub x20, x9, x4",
                "mov x1, x9",
                inout("x0") a => x,
                in("x4") b,
                inout("x20") c => z,
                out("x1") y,
                out("x9") _,
                options(nostack, nomem),
            );
        }
        (x, y, z)
    }

    #[inline(never)]
    fn clobber_abi(a: u64, b: u64) -> u64 {
        let r: u64;
        unsafe {
            asm!(
                "mov x2, #0",
                "2:",
                "add x2, x2, x0",
                "subs x1, x1, #1",
                "b.ne 2b",
                "mov x0, x2",
                inout("x0") a => r,
                inout("x1") b => _,
                clobber_abi("C"),
                options(nostack),
            );
        }
        r
    }

    // A loop over memory with a class register and a vector register.
    #[inline(never)]
    fn sum_bytes(data: &[u8]) -> (u64, f64) {
        let sum: u64;
        let f: f64;
        unsafe {
            asm!(
                "mov {sum}, #0",
                "cbz {len}, 3f",
                "2:",
                "ldrb {t:w}, [{p}], #1",
                "add {sum}, {sum}, {t}",
                "subs {len}, {len}, #1",
                "b.ne 2b",
                "3:",
                "ucvtf d0, {sum}",
                "fmov d1, #0.5",
                "fmul {f:d}, d0, d1",
                p = inout(reg) data.as_ptr() => _,
                len = inout(reg) data.len() => _,
                t = out(reg) _,
                sum = out(reg) sum,
                f = out(vreg) f,
                out("v0") _,
                out("v1") _,
                options(nostack, readonly),
            );
        }
        (sum, f)
    }

    // A constant operand and a 32-bit value.
    #[inline(never)]
    fn with_const(a: u32) -> u32 {
        let r: u32;
        unsafe {
            asm!(
                "mov {r:w}, #{k}",
                "2:",
                "cmp {a:w}, {r:w}",
                "b.ls 3f",
                "lsl {r:w}, {r:w}, #1",
                "b 2b",
                "3:",
                k = const 3,
                a = in(reg) a,
                r = out(reg) r,
                options(nostack, nomem),
            );
        }
        r
    }

    global_asm!(
        ".globl _forge_test_gasm_mix",
        ".p2align 2",
        "_forge_test_gasm_mix:",
        "    eor x0, x0, x1, ror #13",
        "    mov x2, #{k}",
        "    madd x0, x0, x2, x1",
        "    ret",
        k = const 40503,
    );
    global_asm!(
        ".globl _forge_test_gasm_count",
        ".p2align 2",
        "_forge_test_gasm_count:",
        "    mov x1, #0",
        "1:  cbz x0, 2f",
        "    sub x2, x0, #1",
        "    and x0, x0, x2",
        "    add x1, x1, #1",
        "    b 1b",
        "2:  mov x0, x1",
        "    ret",
    );
    unsafe extern "C" {
        fn forge_test_gasm_mix(a: u64, b: u64) -> u64;
        fn forge_test_gasm_count(a: u64) -> u64;
    }

    // `sym` operands: a call to a Rust function, the address of a static.
    static TABLE: [u64; 3] = [11, 0x2222_0000_0000, 33];
    #[inline(never)]
    fn with_syms(a: u64, i: u64) -> u64 {
        let r: u64;
        unsafe {
            asm!(
                "bl {f}",
                "adrp x8, {t}@PAGE",
                "add x8, x8, {t}@PAGEOFF",
                "ldr x8, [x8, x20, lsl #3]",
                "add x0, x0, x8",
                f = sym triple,
                t = sym TABLE,
                inout("x0") a => r,
                in("x20") i,
                clobber_abi("C"),
            );
        }
        r
    }

    // Naked functions: the body is the template; a const operand, a call
    // to a Rust function by `sym`, a local label.
    extern "C" fn triple(x: u64) -> u64 {
        x.wrapping_mul(3)
    }
    #[unsafe(naked)]
    extern "C" fn naked_mix(a: u64, b: u64) -> u64 {
        std::arch::naked_asm!(
            "stp x29, x30, [sp, #-32]!",
            "mov x29, sp",
            "str x1, [sp, #16]",
            "bl {triple}",
            "ldr x1, [sp, #16]",
            "cbz x1, 2f",
            "add x0, x0, x1, lsl #{sh}",
            "2:",
            "ldp x29, x30, [sp], #32",
            "ret",
            triple = sym triple,
            sh = const 4,
        )
    }
    #[unsafe(naked)]
    pub extern "C" fn naked_swap_halves(a: u64) -> u64 {
        std::arch::naked_asm!("ror x0, x0, #32", "ret")
    }

    static COUNTER: Atomic128 = Atomic128::new(0);

    pub fn run() {
        let a = Atomic128::new(black_box(0x0123_4567_89ab_cdef_0011_2233_4455_6677));
        println!("load {:032x}", a.load());
        println!("swap {:032x}", a.swap(black_box(u128::MAX - 5)));
        println!("add  {:032x}", a.fetch_add(black_box(7)));
        println!("load {:032x}", a.load());
        println!("add  {:032x}", a.fetch_add(black_box(1 << 64 | 0xffff_ffff_ffff_ffff)));
        println!("load {:032x}", a.load());
        println!("cas  {:x?}", a.compare_exchange(black_box(5), black_box(9)));
        let cur = a.load();
        println!("cas  {:x?}", a.compare_exchange(black_box(cur), black_box(0xdead_beef_0000_0000_0000_0000_cafe)));
        println!("load {:032x}", a.load());
        println!("casp {:x?}", a.compare_exchange_casp(black_box(1), black_box(2)));
        let cur = a.load();
        println!("casp {:x?}", a.compare_exchange_casp(black_box(cur), black_box(u128::MAX / 3)));
        println!("load {:032x}", a.load());

        let threads: Vec<_> = (0..4u128)
            .map(|t| {
                std::thread::spawn(move || {
                    for i in 0..20_000u128 {
                        COUNTER.fetch_add((t + 1) << 60 | i);
                        let mut cur = COUNTER.load();
                        loop {
                            match COUNTER.compare_exchange(cur, cur.wrapping_add(1 << 100)) {
                                Ok(_) => break,
                                Err(c) => cur = c,
                            }
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        println!("threads {:032x}", COUNTER.load());

        for (x, y, z) in [(1u64, 2u64, 3u64), (u64::MAX, 77, 1 << 33), (0, 0, 0), (12345, 678, 9)] {
            println!("explicit {:?}", explicit(black_box(x), black_box(y), black_box(z)));
            println!("clobber {}", clobber_abi(black_box(x | 1), black_box(y % 50 + 1)));
        }
        let data: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        println!("sum {:?} {:?} {:?}", sum_bytes(black_box(&data)), sum_bytes(black_box(&data[..1])), sum_bytes(black_box(&[])));
        for v in [0u32, 1, 3, 4, 100, 1 << 20] {
            println!("const {}", with_const(black_box(v)));
        }
        for (x, y) in [(1u64, 2u64), (0xffff_0000_ffff_0000, 0x1234_5678_9abc_def0), (0, 0)] {
            let (x, y) = (black_box(x), black_box(y));
            println!("global {:x} {}", unsafe { forge_test_gasm_mix(x, y) }, unsafe { forge_test_gasm_count(x ^ y) });
            let f: extern "C" fn(u64) -> u64 = black_box(naked_swap_halves);
            println!("naked {:x} {:x} {:x}", naked_mix(x, y), naked_swap_halves(y), f(x));
            println!("syms {:x} {:x}", with_syms(x, y % 3), with_syms(y, black_box(1)));
        }
    }
}

#[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
mod a64 {
    pub fn run() {}
}

fn main() {
    a64::run();
}
