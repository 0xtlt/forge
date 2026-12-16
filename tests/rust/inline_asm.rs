// Inline assembly on aarch64: the straight-line templates the plugin
// assembles itself (crates/rustc_codegen_forge/src/asm.rs). The templates
// come from popular crates: libm (fsqrt, frintn, fmadd), half (fcvt),
// constant_time_eq (mrs/msr dit, barriers), cmov (eor, cmp, csel),
// portable-atomic (ldar, ldp). Output must match LLVM.

#[cfg(target_arch = "aarch64")]
mod a64 {
    use std::arch::asm;
    use std::hint::black_box;

    #[inline(never)]
    fn sqrt64(mut x: f64) -> f64 {
        unsafe { asm!("fsqrt {x:d}, {x:d}", x = inout(vreg) x, options(nomem, nostack, pure)) };
        x
    }
    #[inline(never)]
    fn sqrt32(mut x: f32) -> f32 {
        unsafe { asm!("fsqrt {x:s}, {x:s}", x = inout(vreg) x, options(nomem, nostack, pure)) };
        x
    }
    #[inline(never)]
    fn rint64(mut x: f64) -> f64 {
        unsafe { asm!("frintn {x:d}, {x:d}", x = inout(vreg) x, options(nomem, nostack, pure)) };
        x
    }
    #[inline(never)]
    fn fma64(mut x: f64, y: f64, z: f64) -> f64 {
        unsafe { asm!("fmadd {x:d}, {x:d}, {y:d}, {z:d}", x = inout(vreg) x, y = in(vreg) y, z = in(vreg) z, options(nomem, nostack, pure)) };
        x
    }
    #[inline(never)]
    fn fma32(mut x: f32, y: f32, z: f32) -> f32 {
        unsafe { asm!("fmadd {x:s}, {x:s}, {y:s}, {z:s}", x = inout(vreg) x, y = in(vreg) y, z = in(vreg) z, options(nomem, nostack, pure)) };
        x
    }
    // Three instructions sharing a temporary.
    #[inline(never)]
    fn hypot_ish(a: f64, b: f64) -> f64 {
        let r: f64;
        unsafe {
            asm!(
                "fmul {t:d}, {a:d}, {a:d}",
                "fmadd {t:d}, {b:d}, {b:d}, {t:d} // t = b * b + t",
                "fsqrt {r:d}, {t:d}",
                a = in(vreg) a, b = in(vreg) b, t = out(vreg) _, r = lateout(vreg) r,
                options(nomem, nostack, pure)
            )
        };
        r
    }
    // half's conversions: 16-bit values in vector registers.
    #[inline(never)]
    fn f16_to_f32(i: u16) -> f32 {
        let result: f32;
        unsafe { asm!("fcvt {0:s}, {1:h}", out(vreg) result, in(vreg) i, options(pure, nomem, nostack, preserves_flags)) };
        result
    }
    #[inline(never)]
    fn f64_to_f16(f: f64) -> u16 {
        let result: u16;
        unsafe { asm!("fcvt {0:h}, {1:d}", out(vreg) result, in(vreg) f, options(pure, nomem, nostack, preserves_flags)) };
        result
    }
    // cmov's conditional move: flags live from `cmp` to `csel`.
    #[inline(never)]
    fn cmov_ne(dst: u64, src: u64, lhs: u64, rhs: u64) -> u64 {
        let mut out = dst;
        unsafe {
            asm!(
                "eor {tmp}, {lhs}, {rhs}",
                "cmp {tmp}, 0",
                "csel {out}, {src}, {out}, NE",
                lhs = in(reg) lhs, rhs = in(reg) rhs, src = in(reg) src, out = inout(reg) out, tmp = out(reg) _,
                options(pure, nomem, nostack)
            )
        };
        out
    }
    #[inline(never)]
    fn cmov_eq32(dst: u32, src: u32, cond: u8) -> u32 {
        let mut out = dst;
        unsafe {
            asm!(
                "cmp {c:w}, #0", "csel {out:w}, {src:w}, {out:w}, eq",
                c = in(reg) cond as u32, src = in(reg) src, out = inout(reg) out,
                options(pure, nomem, nostack)
            )
        };
        out
    }
    #[inline(never)]
    fn arith(a: u64, b: u64) -> (u64, u64, u32, u64, u64) {
        let (q, r, lz, hi, cnt): (u64, u64, u32, u64, u64);
        unsafe {
            asm!(
                "udiv {q}, {a}, {b}",
                "mul {t}, {q}, {b}",
                "sub {r}, {a}, {t}",
                "clz {lz:w}, {r:w}",
                "umulh {hi}, {a}, {b}",
                "mov {c}, #{k}",
                "adds {c}, {c}, {a}",
                "cset {c}, cs",
                "add {c}, {c}, #7",
                a = in(reg) a, b = in(reg) b, q = out(reg) q, t = out(reg) _, r = out(reg) r, lz = out(reg) lz, hi = out(reg) hi,
                c = out(reg) cnt, k = const 41,
                options(pure, nomem, nostack)
            )
        };
        (q, r, lz, hi, cnt)
    }
    // Memory operands, a system register, barriers.
    #[inline(never)]
    fn memory(p: &mut [u64; 4]) -> (u64, u64, u64, u32) {
        let (a, lo, hi, w): (u64, u64, u64, u32);
        unsafe {
            asm!(
                "ldar {a}, [{p}]",
                "ldp {lo}, {hi}, [{q}]",
                "dmb ishld",
                "add {a}, {a}, {lo}",
                "str {a}, [{p}]",
                "stp {hi}, {lo}, [{q}]",
                "ldr {w:w}, [{q}]",
                "isb",
                p = in(reg) p.as_mut_ptr(), q = in(reg) p.as_mut_ptr().add(2), a = out(reg) a, lo = out(reg) lo, hi = out(reg) hi, w = out(reg) w,
                options(nostack)
            )
        };
        (a, lo, hi, w)
    }
    #[inline(never)]
    fn flags_roundtrip(v: u64) -> (u64, u64) {
        let (nzcv, fpcr): (u64, u64);
        unsafe {
            asm!(
                "msr nzcv, {v}",
                "mrs {n}, nzcv",
                "mrs {f}, fpcr",
                "nop",
                v = in(reg) v, n = out(reg) nzcv, f = out(reg) fpcr,
                options(nomem, nostack)
            )
        };
        (nzcv, fpcr)
    }

    // zlib-rs's CRC32 step: a 32-bit accumulator and 64-bit data.
    #[inline(never)]
    fn crc_step(mut crc: u32, data: u64, byte: u8) -> u32 {
        unsafe {
            asm!(
                "crc32x {c:w}, {c:w}, {d}",
                "crc32cb {c:w}, {c:w}, {b:w}",
                c = inout(reg) crc, d = in(reg) data, b = in(reg) byte,
                options(pure, nomem, nostack, preserves_flags)
            )
        };
        crc
    }
    // objc2's marker after a call: an explicit register input, a no-op move.
    #[inline(never)]
    fn marker(v: usize) -> usize {
        unsafe { asm!("mov fp, fp", in("x0") v, lateout("x9") _, options(nomem, preserves_flags, nostack)) };
        v + 1
    }
    // cmov's 16-bit select: a bitmask immediate, narrow values in registers.
    #[inline(never)]
    fn cmov_u16(dst: u16, src: u16, cond: u8) -> u16 {
        let mut out = dst;
        unsafe {
            asm!(
                "tst {0:w}, 0xff",
                "csel {1:w}, {2:w}, {3:w}, NE",
                in(reg) cond, inlateout(reg) out, in(reg) src, in(reg) dst,
                options(pure, nomem, nostack)
            )
        };
        out
    }
    #[inline(never)]
    fn masks(a: u64, b: u32) -> (u64, u64, u32, u64) {
        let (x, y, z, w): (u64, u64, u32, u64);
        unsafe {
            asm!(
                "and {x}, {a}, #0xff00ff00ff00ff00",
                "orr {y}, {a}, #0x7ffffffffffffffe",
                "eor {z:w}, {b:w}, #0x80000001",
                "ands {w}, {a}, #0x3c",
                "cinc {w}, {w}, eq",
                a = in(reg) a, b = in(reg) b, x = out(reg) x, y = out(reg) y, z = out(reg) z, w = out(reg) w,
                options(pure, nomem, nostack)
            )
        };
        (x, y, z, w)
    }
    // constant_time_eq's NEON compare: vector registers with arrangements.
    #[inline(never)]
    fn bytes_eq_mask(a: [u8; 16], b: [u8; 16]) -> u64 {
        use std::arch::aarch64::*;
        unsafe {
            let (a, b) = (vld1q_u8(a.as_ptr()), vld1q_u8(b.as_ptr()));
            let (c, m): (uint8x16_t, uint8x8_t);
            asm!("cmeq {c:v}.16b, {a:v}.16b, {b:v}.16b", c = lateout(vreg) c, a = in(vreg) a, b = in(vreg) b, options(pure, nomem, preserves_flags, nostack));
            let d: uint8x16_t;
            asm!("and {d:v}.16b, {c:v}.16b, {a:v}.16b", "orr {d:v}.16b, {d:v}.16b, {c:v}.16b", d = out(vreg) d, c = in(vreg) c, a = in(vreg) a, options(pure, nomem, preserves_flags, nostack));
            asm!("shrn {m:v}.8b, {d:v}.8h, #{n}", m = lateout(vreg) m, d = in(vreg) d, n = const 4, options(pure, nomem, preserves_flags, nostack));
            let bits: u64;
            asm!("fmov {x}, {m:d}", x = lateout(reg) bits, m = in(vreg) m, options(pure, nomem, preserves_flags, nostack));
            bits
        }
    }
    // half's vector conversions, with the in-place `fcvtn2`.
    #[inline(never)]
    fn f64x4_to_f16x4(v: &[f64; 4]) -> [u16; 4] {
        use std::arch::aarch64::*;
        unsafe {
            let (low, high) = (vld1q_f64(v.as_ptr()), vld1q_f64(v.as_ptr().add(2)));
            let result: uint16x4_t;
            asm!(
                "fcvtn {1:v}.2s, {2:v}.2d",
                "fcvtn2 {1:v}.4s, {3:v}.2d",
                "fcvtn {0:v}.4h, {1:v}.4s",
                lateout(vreg) result, out(vreg) _, in(vreg) low, in(vreg) high,
                options(pure, nomem, nostack)
            );
            std::mem::transmute(result)
        }
    }
    #[inline(never)]
    fn f16x4_to_f64x4(v: &[u16; 4]) -> [f64; 4] {
        use std::arch::aarch64::*;
        unsafe {
            let vec: uint16x4_t = std::mem::transmute(*v);
            let (low, high): (float64x2_t, float64x2_t);
            asm!(
                "fcvtl {2:v}.4s, {3:v}.4h",
                "fcvtl {0:v}.2d, {2:v}.2s",
                "fcvtl2 {1:v}.2d, {2:v}.4s",
                lateout(vreg) low, lateout(vreg) high, out(vreg) _, in(vreg) vec,
                options(pure, nomem, nostack)
            );
            std::mem::transmute([low, high])
        }
    }

    #[inline(never)]
    fn negative_consts() -> (i64, i64, i64) {
        let (a, b, c);
        unsafe {
            asm!("mov {0}, #{1}", out(reg) a, const -2i32, options(pure, nomem, nostack));
            asm!("mov {0}, #{1}", out(reg) b, const -1i8, options(pure, nomem, nostack));
            asm!("mov {0}, #{1}", out(reg) c, const -300i16, options(pure, nomem, nostack));
        }
        (a, b, c)
    }

    pub fn run() {
        assert_eq!(negative_consts(), (-2, -1, -300));
        for (d, s, c) in [(1u16, 2u16, 0u8), (1, 2, 1), (0xffff, 0x1234, 0x80), (7, 9, 0)] {
            println!("cmov16 {}", cmov_u16(black_box(d), black_box(s), black_box(c)));
        }
        for (a, b) in [(0x0123_4567_89ab_cdefu64, 0x8000_0000u32), (u64::MAX, 1), (0x40, 0xffff_ffff), (0, 0)] {
            println!("masks {:x?}", masks(black_box(a), black_box(b)));
        }
        println!("marker {} crc {:08x}", marker(black_box(41)), crc_step(black_box(!0), black_box(0x0123_4567_89ab_cdef), black_box(0x5a)));
        let a: [u8; 16] = std::array::from_fn(|i| (i * 7) as u8);
        let mut b = a;
        println!("eq {:x}", bytes_eq_mask(black_box(a), black_box(b)));
        b[3] ^= 1;
        b[12] = 0;
        println!("eq {:x}", bytes_eq_mask(black_box(a), black_box(b)));
        let h = f64x4_to_f16x4(black_box(&[1.5, -2.25, 1e-3, 65504.0]));
        println!("f16x4 {h:04x?} {:?}", f16x4_to_f64x4(black_box(&h)));
        for x in [0.0f64, 2.0, 1e-300, 12345.678, 0.5, 2.5, -3.5, 1e20] {
            let x = black_box(x);
            println!(
                "{x}: {} {} {} {} {} {}",
                sqrt64(x.abs()),
                sqrt32(x.abs() as f32),
                rint64(x),
                fma64(x, 1.5, -0.25),
                fma32(x as f32, 0.1, 7.0),
                hypot_ish(x, 3.0)
            );
            let h = f64_to_f16(x);
            println!("  f16 {h:04x} {}", f16_to_f32(h));
        }
        for (a, b) in [(1u64, 1u64), (5, 9), (u64::MAX, 0), (0, 0), (1 << 40, 1 << 40)] {
            let (a, b) = (black_box(a), black_box(b));
            println!("cmov {} {} {}", cmov_ne(100, 200, a, b), cmov_eq32(7, 8, (a == b) as u8), cmov_eq32(7, 8, (a & 0xff) as u8));
        }
        for (a, b) in [(100u64, 7u64), (u64::MAX, 3), (1 << 63, 0xffff_ffff), (12, 13)] {
            println!("arith {:?}", arith(black_box(a), black_box(b)));
        }
        let mut m = [10u64, 20, 0x1_0000_0030, 40];
        let r = memory(black_box(&mut m));
        println!("memory {r:?} {m:?}");
        let (n, f) = flags_roundtrip(black_box(0x6000_0000));
        println!("nzcv {n:x} fpcr {f:x}");
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod a64 {
    pub fn run() {}
}

fn main() {
    a64::run();
}
