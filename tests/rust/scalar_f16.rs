#![feature(f16)]
#![allow(unnecessary_transmutes)]
use std::hint::black_box as bb;
#[repr(C)]
#[derive(Clone, Copy)]
struct Hfa(f16, f16, f16, f16);
#[inline(never)]
extern "C" fn hfa(x: Hfa) -> Hfa {
    Hfa(x.3, x.2, x.1, x.0)
}
#[inline(never)]
extern "C" fn scalar(x: f16) -> f16 {
    -x
}
fn bits(x: f16) -> u16 {
    let raw = bb(x.to_bits());
    if raw & 0x7fff > 0x7c00 { 0x7e00 } else { raw }
}
unsafe extern "C" {
    fn llvm_half_hfa(x: Hfa) -> Hfa;
    fn llvm_half_scalar(x: f16) -> f16;
    fn llvm_half_variadic(n: i32, ...) -> f64;
}
fn main() {
    for raw in [0, 0x8000, 1, 0x3ff, 0x400, 0x3555, 0x3c00, 0xbc00, 0x7bff, 0x7c00, 0xfc00, 0x7e01, 0x7c01, 0xfc01] {
        let x = bb(f16::from_bits(bb(raw)));
        let y = bb(0.75f16);
        // Nightly LLVM's direct half-to-i128 runtime conversion truncates
        // to 64 bits on this host. Check Forge against widening first.
        #[cfg(forge)]
        {
            assert_eq!(x as i128, x as f32 as i128);
            assert_eq!(x as u128, x as f32 as u128);
        }
        let mut slot = [x; 3];
        unsafe {
            std::ptr::write_volatile(&mut slot[1], x);
        }
        let loaded = unsafe { std::ptr::read_volatile(&slot[1]) };
        println!("raw {raw:x} {} {} {}", loaded.to_bits(), unsafe { std::mem::transmute::<f16, u16>(x) }, scalar(x).to_bits());
        for v in [
            x + y,
            x - y,
            x * y,
            x / y,
            x % y,
            -x,
            x.abs(),
            x.copysign(y),
            x.min(y),
            x.max(y),
            x.sqrt(),
            x.floor(),
            x.ceil(),
            x.trunc(),
            x.round(),
            x.round_ties_even(),
            x.mul_add(y, y),
        ] {
            print!("{:x} ", bits(v));
        }
        println!(
            "{} {} {} {} {} {} {} {} {} {}",
            x == y,
            x < y,
            x <= y,
            x as i8,
            x as u8,
            x as i64,
            x as u64,
            x as f32 as i128,
            x as f32 as u128,
            (x as f64).to_bits()
        );
        unsafe {
            // Without half registers (x86-64), C negates through `float`,
            // which quiets a signalling NaN.
            let quiet = if x.is_nan() { 0x200 } else { 0 };
            assert_eq!(llvm_half_scalar(x).to_bits() | quiet, (-x).to_bits() | quiet);
            let h = llvm_half_hfa(bb(Hfa(x, y, -x, -y)));
            assert_eq!(h.3.to_bits(), x.to_bits());
            assert_eq!(h.0.to_bits(), (-y).to_bits());
            let v = llvm_half_variadic(1, x as f64);
            if !x.is_nan() {
                assert_eq!(v.to_bits(), (x as f64).to_bits());
            }
        }
        let h = hfa(bb(Hfa(x, y, -x, -y)));
        println!("hfa {:x} {:x} {:x} {:x}", bits(h.0), bits(h.1), bits(h.2), bits(h.3));
        if x.is_finite() {
            let s = x.to_string();
            let parsed: f16 = s.parse().unwrap();
            println!("{s} {:x}", bits(parsed));
        }
    }
    for x in [0.0, -0.0, 1.00048828125, 1.0004882812500002, 65504.0, 65520.0, 2f64.powi(-25), 2f64.powi(-24)] {
        println!("cast {:x} {:x}", bits(bb(x) as f16), bits(bb(x as f32) as f16));
    }
    for x in [0i64, 1, -1, 2049, 65504, 65520, i64::MAX, i64::MIN] {
        println!("int {:x}", bits(bb(x) as f16));
    }
    let mut hash = 0u64;
    let mut state = 123456789u32;
    for _ in 0..20000 {
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            bb(f16::from_bits((state >> 16) as u16))
        };
        let x = next();
        let y = next();
        let z = next();
        for v in [x + y, x - y, x * y, x / y, x.mul_add(y, z), x.min(y), x.max(y)] {
            hash = hash.wrapping_mul(31).wrapping_add(bits(v) as u64);
        }
    }
    println!("random {hash:x}");
    // Exercise every half encoding through memory, casts, and bitcasts.
    for raw in 0..=u16::MAX {
        let x = bb(f16::from_bits(bb(raw)));
        assert_eq!((-x).to_bits(), raw ^ 0x8000);
        assert_eq!(x.abs().to_bits(), raw & 0x7fff);
        assert_eq!(x.copysign(bb(-1f16)).to_bits(), raw | 0x8000);
        if !x.is_nan() {
            assert_eq!((x as f32 as f16).to_bits(), raw);
        }
    }
}
