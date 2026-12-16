#![feature(f16)]

use scalar_f16_interop_lib::*;
use std::hint::black_box as bb;

fn main() {
    for raw in [0x0000u16, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3555, 0x3c00, 0xbc00, 0x7bff, 0x7c00, 0xfc00, 0x7e00] {
        let a = bb(f16::from_bits(raw));
        let b = bb(0.75f16);
        let c = bb(-1.25f16);

        let sum = c_add(a, b);
        let fma = rust_fma_like(a, b, c);
        let w = c_wrap(bb(WrapF16(a)));
        let p = c_pair(bb(PairF16(a, b)));
        let t = c_triple(bb(TripleF16(a, b, c)));
        let q = c_quad(bb(QuadF16(a, b, c, -a)));
        let mif = c_mixed_if(bb(MixedIF(41, a)));
        let m32 = c_mixed_f16f32(bb(MixedF16F32(a, 2.5f32)));
        let o1 = rust_opt(bb(Some(a)));
        let o2 = rust_opt(bb(None));

        let norm = |x: f16| {
            let bits = x.to_bits();
            if bits & 0x7fff > 0x7c00 { 0x7e00 } else { bits }
        };
        println!(
            "{raw:04x}: {:04x} {:04x} {:04x} {:04x},{:04x} {:04x},{:04x},{:04x} {:04x},{:04x},{:04x},{:04x} {},{:04x} {:04x},{:08x} {:?} {:?}",
            norm(sum),
            norm(fma),
            w.0.to_bits(),
            p.0.to_bits(), p.1.to_bits(),
            t.0.to_bits(), t.1.to_bits(), t.2.to_bits(),
            q.0.to_bits(), q.1.to_bits(), q.2.to_bits(), q.3.to_bits(),
            mif.0, mif.1.to_bits(),
            m32.0.to_bits(), m32.1.to_bits(),
            o1.map(norm),
            o2.map(norm),
        );
    }

    let many = c_many(
        bb(1.0f16), bb(2.0f16), bb(3.0f16), bb(4.0f16),
        bb(5.0f16), bb(6.0f16), bb(7.0f16), bb(8.0f16),
        bb(9.0f16), bb(10.0f16), bb(11.0f16), bb(12.0f16),
    );
    assert_eq!(many, 78.0f16);
    println!("many: {:04x}", many.to_bits());
}
