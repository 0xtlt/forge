#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box};

    fn fnv(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for &b in bytes {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
        h
    }

    // x87 and SSE state. The legacy region holds MXCSR at byte 24; the
    // header at byte 512 holds XSTATE_BV and, for the compacted form, XCOMP_BV.
    const MASK: u64 = 0b11;

    #[repr(align(64))]
    struct Area([u8; 4096]);

    fn word(a: &Area, off: usize) -> u32 {
        u32::from_le_bytes([a.0[off], a.0[off + 1], a.0[off + 2], a.0[off + 3]])
    }

    fn qword(a: &Area, off: usize) -> u64 {
        word(a, off) as u64 | (word(a, off + 4) as u64) << 32
    }

    fn set_word(a: &mut Area, off: usize, v: u32) {
        a.0[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn set_qword(a: &mut Area, off: usize, v: u64) {
        a.0[off..off + 8].copy_from_slice(&v.to_le_bytes());
    }

    // MXCSR as the next XSAVE sees it: the compiler may move a plain
    // `_mm_getcsr` across a restore, never a store to memory.
    #[inline(never)]
    fn csr() -> u32 {
        let mut a = Area([0; 4096]);
        unsafe { save64(&mut a, 0b10) };
        word(&a, 24)
    }

    // Each step is its own non-inlined function so no vector or x87 state
    // stays live across a restore.
    #[inline(never)]
    #[target_feature(enable = "xsave")]
    unsafe fn save64(a: &mut Area, mask: u64) {
        _xsave64(black_box(a.0.as_mut_ptr()), black_box(mask));
    }

    #[inline(never)]
    #[target_feature(enable = "xsave")]
    unsafe fn save(a: &mut Area, mask: u64) {
        _xsave(black_box(a.0.as_mut_ptr()), black_box(mask));
    }

    #[inline(never)]
    #[target_feature(enable = "xsave")]
    unsafe fn rstor64(a: &Area, mask: u64) {
        _xrstor64(black_box(a.0.as_ptr()), black_box(mask));
    }

    #[inline(never)]
    #[target_feature(enable = "xsave")]
    unsafe fn rstor(a: &Area, mask: u64) {
        _xrstor(black_box(a.0.as_ptr()), black_box(mask));
    }

    #[inline(never)]
    #[target_feature(enable = "xsave,xsaveopt")]
    unsafe fn save_opt(a: &mut Area, mask: u64) {
        _xsaveopt64(black_box(a.0.as_mut_ptr()), black_box(mask));
    }

    #[inline(never)]
    #[target_feature(enable = "xsave,xsaveopt")]
    unsafe fn save_opt32(a: &mut Area, mask: u64) {
        _xsaveopt(black_box(a.0.as_mut_ptr()), black_box(mask));
    }

    #[inline(never)]
    #[target_feature(enable = "xsave,xsavec")]
    unsafe fn save_c64(a: &mut Area, mask: u64) {
        _xsavec64(black_box(a.0.as_mut_ptr()), black_box(mask));
    }

    #[inline(never)]
    #[target_feature(enable = "xsave,xsavec")]
    unsafe fn save_c(a: &mut Area, mask: u64) {
        _xsavec(black_box(a.0.as_mut_ptr()), black_box(mask));
    }

    // Privileged: compiled, never run at user level.
    #[inline(never)]
    #[target_feature(enable = "xsave,xsaves")]
    unsafe fn privileged(a: &mut Area, run: bool) {
        if run {
            _xsaves64(a.0.as_mut_ptr(), MASK);
            _xrstors64(a.0.as_ptr(), MASK);
            _xsaves(a.0.as_mut_ptr(), MASK);
            _xrstors(a.0.as_ptr(), MASK);
            _xsetbv(0, MASK);
        }
    }

    fn xsave() {
        let has = is_x86_feature_detected!("xsave");
        let mut bytes = vec![has as u8];
        if has {
            let orig = csr();
            #[allow(deprecated)]
            let direct = unsafe { _mm_getcsr() };
            assert_eq!(orig, direct, "xsave64 mxcsr vs stmxcsr");

            // XSAVE writes MXCSR and the selected XSTATE_BV bits; it leaves
            // the bytes of unselected components alone.
            let mut a = Area([0; 4096]);
            a.0[600] = 0x5A;
            unsafe { save64(&mut a, MASK) };
            assert_eq!(word(&a, 24), orig, "xsave64 mxcsr");
            assert_eq!(qword(&a, 512) & !MASK, 0, "xsave64 xstate_bv");
            assert_eq!(a.0[600], 0x5A, "xsave64 wrote an unselected component");

            // A 64-bit mask splits into EDX:EAX: bits above 31 must not
            // reach EAX (bit 1 would select SSE again).
            let mut s = Area([0; 4096]);
            set_word(&mut s, 24, 0x1234);
            unsafe { save64(&mut s, 0b1 | (0b10 << 32)) };
            assert_eq!(word(&s, 24), 0x1234, "xsave64 hi mask reached eax");

            // Restore a modified image, then the original.
            let mut b = Area(a.0);
            set_word(&mut b, 24, orig | 0x8000);
            set_qword(&mut b, 512, 0b10);
            unsafe { rstor64(&b, MASK) };
            let with_ftz = csr();
            unsafe { rstor64(&a, MASK) };
            assert_eq!(with_ftz, orig | 0x8000, "xrstor64 mxcsr");
            assert_eq!(csr(), orig, "xrstor64 original");

            // A restore whose mask leaves SSE out keeps MXCSR.
            unsafe { rstor64(&b, 0b01) };
            assert_eq!(csr(), orig, "xrstor64 x87-only touched mxcsr");

            // The 32-bit forms.
            let mut d = Area([0; 4096]);
            unsafe { save(&mut d, MASK) };
            assert_eq!(word(&d, 24), orig, "xsave mxcsr");
            let mut e = Area(d.0);
            set_word(&mut e, 24, orig ^ 0x40);
            set_qword(&mut e, 512, 0b10);
            unsafe { rstor(&e, MASK) };
            let flipped = csr();
            unsafe { rstor(&d, MASK) };
            assert_eq!(flipped, orig ^ 0x40, "xrstor mxcsr");
            assert_eq!(csr(), orig, "xrstor original");

            let opt = is_x86_feature_detected!("xsaveopt");
            bytes.push(opt as u8);
            if opt {
                let mut o = Area([0; 4096]);
                o.0[600] = 0x5A;
                unsafe { save_opt(&mut o, MASK) };
                unsafe { save_opt32(&mut o, MASK) };
                assert_eq!(qword(&o, 512) & !MASK, 0, "xsaveopt xstate_bv");
                assert_eq!(o.0[600], 0x5A, "xsaveopt wrote an unselected component");
            }

            let c = is_x86_feature_detected!("xsavec");
            bytes.push(c as u8);
            if c {
                for wide in [true, false] {
                    let mut k = Area([0; 4096]);
                    unsafe {
                        if wide {
                            save_c64(&mut k, MASK)
                        } else {
                            save_c(&mut k, MASK)
                        }
                    };
                    let comp = qword(&k, 520);
                    assert_eq!(
                        comp,
                        (1 << 63) | MASK,
                        "xsavec xcomp_bv {comp:#x} wide={wide}"
                    );
                    // The compacted image restores with plain XRSTOR.
                    unsafe { rstor64(&k, MASK) };
                    assert_eq!(csr(), orig, "xsavec image restore");
                }
            }
        }
        unsafe { privileged(&mut Area([0; 4096]), black_box(false)) };
        println!("xsave: {} {:016x}", has, fnv(&bytes));
    }

    pub fn run() {
        xsave();
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
