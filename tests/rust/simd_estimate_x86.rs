#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};
    #[inline(never)]
    unsafe fn estimates(a: [u32; 4]) -> [[u32; 4]; 4] {
        let a = transmute(a);
        [_mm_rcp_ps(a), _mm_rcp_ss(a), _mm_rsqrt_ps(a), _mm_rsqrt_ss(a)].map(|x| transmute(x))
    }
    pub fn run() {
        let edge = [0, 0x80000000, 1, 0x80000001, 0x3f800000, 0xbf800000,
            0x7f800000, 0xff800000, 0x7fc12345, 0xff812345, 0x7f7fffff, 0x00800000];
        let mut hash = 0u64;
        let mut state = 17u32;
        for i in 0..2012 {
            let a = black_box(std::array::from_fn(|j| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                if i < edge.len() { edge[(i + j) % edge.len()] } else { state }
            }));
            let r = unsafe { estimates(a) };
            for (op, v) in r.into_iter().enumerate() {
                if op % 2 == 1 { assert_eq!(&v[1..], &a[1..], "scalar upper lanes"); }
                for bits in v { hash = hash.rotate_left(7) ^ bits as u64; }
            }
        }
        println!("SSE estimates: {hash:016x}");
    }
}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
