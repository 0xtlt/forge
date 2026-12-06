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

    const CALLS: usize = 256;

    macro_rules! step_fn {
        ($name:ident, $feature:literal, $intr:ident, $ty:ty) => {
            #[target_feature(enable = $feature)]
            unsafe fn $name() -> (bool, $ty) {
                let mut v: $ty = 0;
                for _ in 0..10 {
                    let cf = $intr(&mut v);
                    assert!(cf == 0 || cf == 1, "carry flag {cf}");
                    if cf == 1 {
                        return (true, v);
                    }
                    assert_eq!(v, 0, "failed step must return zero");
                }
                (false, 0)
            }
        };
    }

    step_fn!(rdrand16, "rdrand", _rdrand16_step, u16);
    step_fn!(rdrand32, "rdrand", _rdrand32_step, u32);
    step_fn!(rdrand64, "rdrand", _rdrand64_step, u64);
    step_fn!(rdseed16, "rdseed", _rdseed16_step, u16);
    step_fn!(rdseed32, "rdseed", _rdseed32_step, u32);
    step_fn!(rdseed64, "rdseed", _rdseed64_step, u64);

    // Returns (successes, saw at least two distinct values).
    fn sample<T: Copy + PartialEq>(mut f: impl FnMut() -> (bool, T)) -> (usize, bool) {
        let mut ok = 0;
        let mut first = None;
        let mut distinct = false;
        for _ in 0..CALLS {
            let (cf, v) = black_box(f());
            if cf {
                ok += 1;
                match first {
                    None => first = Some(v),
                    Some(x) => distinct |= x != v,
                }
            }
        }
        (ok, distinct)
    }

    fn rdrand() {
        let has_rdrand = is_x86_feature_detected!("rdrand");
        let has_rdseed = is_x86_feature_detected!("rdseed");
        let mut bytes = vec![has_rdrand as u8];
        if has_rdrand {
            let r = [
                sample(|| unsafe { rdrand16() }),
                sample(|| unsafe { rdrand32() }),
                sample(|| unsafe { rdrand64() }),
            ];
            for (i, (ok, distinct)) in r.into_iter().enumerate() {
                assert!(ok >= CALLS * 3 / 4, "rdrand width {i}: only {ok}/{CALLS} succeeded");
                assert!(distinct, "rdrand width {i}: all values equal");
                bytes.extend_from_slice(&[(ok >= CALLS * 3 / 4) as u8, distinct as u8]);
            }
        }
        bytes.push(has_rdseed as u8);
        if has_rdseed {
            let r = [
                sample(|| unsafe { rdseed16() }),
                sample(|| unsafe { rdseed32() }),
                sample(|| unsafe { rdseed64() }),
            ];
            for (i, (ok, distinct)) in r.into_iter().enumerate() {
                // RDSEED may legitimately fail more often than RDRAND.
                assert!(ok >= 1, "rdseed width {i}: never succeeded");
                assert!(ok < 2 || distinct, "rdseed width {i}: all values equal");
                bytes.extend_from_slice(&[(ok >= 1) as u8, (ok < 2 || distinct) as u8]);
            }
        }
        println!("rdrand: {} {:016x}", has_rdrand, fnv(&bytes));
    }

    #[repr(align(16))]
    struct Area([u8; 512]);

    fn word(a: &Area, off: usize) -> u32 {
        u32::from_le_bytes([a.0[off], a.0[off + 1], a.0[off + 2], a.0[off + 3]])
    }

    fn set_word(a: &mut Area, off: usize, v: u32) {
        a.0[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    // Each step is its own non-inlined function so the compiler keeps no
    // vector or x87 state live across a restore.
    #[inline(never)]
    #[target_feature(enable = "fxsr")]
    unsafe fn save64(a: &mut Area) {
        _fxsave64(black_box(a.0.as_mut_ptr()));
    }

    #[inline(never)]
    #[target_feature(enable = "fxsr")]
    unsafe fn rstor64(a: &Area) {
        _fxrstor64(black_box(a.0.as_ptr()));
    }

    #[inline(never)]
    #[target_feature(enable = "fxsr")]
    unsafe fn save32(a: &mut Area) {
        _fxsave(black_box(a.0.as_mut_ptr()));
    }

    #[inline(never)]
    #[target_feature(enable = "fxsr")]
    unsafe fn rstor32(a: &Area) {
        _fxrstor(black_box(a.0.as_ptr()));
    }

    #[allow(deprecated)]
    #[inline(never)]
    fn csr() -> u32 {
        // The volatile store keeps an optimizer from treating this as a pure
        // function and reusing an MXCSR read from before a restore.
        static mut LAST: u32 = 0;
        unsafe {
            let v = _mm_getcsr();
            std::ptr::write_volatile(&raw mut LAST, v);
            v
        }
    }

    fn fxsr() {
        let has = is_x86_feature_detected!("fxsr");
        let mut bytes = vec![has as u8];
        if has {
            let orig = csr();
            let mut a = Area([0xA5; 512]);
            unsafe { save64(&mut a) };
            let fcw = word(&a, 0) & 0xFFFF;
            let mxcsr = word(&a, 24);
            let fcw_ok = if cfg!(windows) { fcw & 0x3F == 0x3F } else { fcw == 0x037F };
            assert!(fcw_ok, "fcw {fcw:#06x}");
            assert_eq!(mxcsr, orig, "fxsave64 mxcsr");

            // Restore a modified image through FXRSTOR64.
            let mut b = Area(a.0);
            set_word(&mut b, 24, orig | 0x8000);
            unsafe { rstor64(&b) };
            let with_ftz = csr();
            assert_eq!(with_ftz, orig | 0x8000, "fxrstor64 mxcsr");
            let mut c = Area([0x5A; 512]);
            unsafe { save64(&mut c) };
            assert_eq!(word(&c, 24), orig | 0x8000, "fxsave64 after restore");

            unsafe { rstor64(&a) };
            let back = csr();
            assert_eq!(back, orig, "fxrstor64 original");

            // Same through the legacy 32-bit forms.
            let mut d = Area([0xC3; 512]);
            unsafe { save32(&mut d) };
            let fcw32 = word(&d, 0) & 0xFFFF;
            assert_eq!(word(&d, 24), orig, "fxsave mxcsr");
            assert_eq!(fcw32, fcw, "fxsave fcw");
            let mut e = Area(d.0);
            set_word(&mut e, 24, orig ^ 0x40);
            unsafe { rstor32(&e) };
            let flipped = csr();
            assert_eq!(flipped, orig ^ 0x40, "fxrstor mxcsr");
            unsafe { rstor32(&d) };
            let back32 = csr();
            assert_eq!(back32, orig, "fxrstor original");

            bytes.extend_from_slice(&[
                fcw_ok as u8,
                (mxcsr == orig) as u8,
                (with_ftz == orig | 0x8000) as u8,
                (word(&c, 24) == orig | 0x8000) as u8,
                (back == orig) as u8,
                (fcw32 == fcw) as u8,
                (flipped == orig ^ 0x40) as u8,
                (back32 == orig) as u8,
            ]);
        }
        println!("fxsr: {} {:016x}", has, fnv(&bytes));
    }

    pub fn run() {
        rdrand();
        fxsr();
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
