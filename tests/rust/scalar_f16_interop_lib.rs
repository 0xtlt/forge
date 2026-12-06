#![feature(f16)]

#[repr(C)]
#[derive(Clone, Copy)]
pub struct WrapF16(pub f16);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PairF16(pub f16, pub f16);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TripleF16(pub f16, pub f16, pub f16);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct QuadF16(pub f16, pub f16, pub f16, pub f16);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MixedIF(pub i16, pub f16);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MixedF16F32(pub f16, pub f32);

#[inline(never)]
pub extern "C" fn c_add(a: f16, b: f16) -> f16 {
    a + b
}

#[inline(never)]
pub fn rust_fma_like(a: f16, b: f16, c: f16) -> f16 {
    a.mul_add(b, c)
}

#[inline(never)]
pub extern "C" fn c_many(
    a0: f16, a1: f16, a2: f16, a3: f16, a4: f16, a5: f16,
    a6: f16, a7: f16, a8: f16, a9: f16, a10: f16, a11: f16,
) -> f16 {
    a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11
}

#[inline(never)]
pub extern "C" fn c_wrap(x: WrapF16) -> WrapF16 {
    WrapF16(-x.0)
}

#[inline(never)]
pub extern "C" fn c_pair(x: PairF16) -> PairF16 {
    PairF16(x.1, x.0)
}

#[inline(never)]
pub extern "C" fn c_triple(x: TripleF16) -> TripleF16 {
    TripleF16(x.2, x.1, x.0)
}

#[inline(never)]
pub extern "C" fn c_quad(x: QuadF16) -> QuadF16 {
    QuadF16(x.3, x.2, x.1, x.0)
}

#[inline(never)]
pub extern "C" fn c_mixed_if(x: MixedIF) -> MixedIF {
    MixedIF(x.0.wrapping_add(1), -x.1)
}

#[inline(never)]
pub extern "C" fn c_mixed_f16f32(x: MixedF16F32) -> MixedF16F32 {
    MixedF16F32(-x.0, x.1 + 1.0f32)
}

#[inline(never)]
pub fn rust_opt(x: Option<f16>) -> Option<f16> {
    x.map(|v| v + 0.5f16)
}
