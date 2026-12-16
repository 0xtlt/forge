#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};
    #[inline(never)]
    unsafe fn shifts(a: [u64; 2], count: [u64; 2]) -> [[u8; 16]; 8] {
        let (a, count) = (transmute(a), transmute(count));
        [_mm_sll_epi16(a,count), _mm_sll_epi32(a,count), _mm_sll_epi64(a,count),
         _mm_srl_epi16(a,count), _mm_srl_epi32(a,count), _mm_srl_epi64(a,count),
         _mm_sra_epi16(a,count), _mm_sra_epi32(a,count)].map(|v| transmute(v))
    }
    pub fn run() {
        let counts = [0,1,15,16,17,31,32,33,63,64,65,u32::MAX as u64,1 << 32,1 << 63,u64::MAX];
        let mut state = 17u64;
        let mut hash = 0u64;
        for _ in 0..256 { for count in counts {
            let a = black_box(std::array::from_fn(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1); state
            }));
            // Upper count bits are deliberately nonzero: only the low u64 counts.
            let got = unsafe { shifts(a, black_box([count, 0xfedcba9876543210])) };
            macro_rules! check {
                ($op:expr,$ty:ty,$n:expr,$calc:expr) => {{
                    let lanes: [$ty; $n] = unsafe { transmute(a) };
                    let expected: [u8; 16] = unsafe { transmute(lanes.map($calc)) };
                    assert_eq!(got[$op], expected, "op={} count={count}", $op);
                }};
            }
            check!(0,u16,8,|x: u16| if count >= 16 {0} else {x << count});
            check!(1,u32,4,|x: u32| if count >= 32 {0} else {x << count});
            check!(2,u64,2,|x: u64| if count >= 64 {0} else {x << count});
            check!(3,u16,8,|x: u16| if count >= 16 {0} else {x >> count});
            check!(4,u32,4,|x: u32| if count >= 32 {0} else {x >> count});
            check!(5,u64,2,|x: u64| if count >= 64 {0} else {x >> count});
            check!(6,i16,8,|x: i16| x >> count.min(15));
            check!(7,i32,4,|x: i32| x >> count.min(31));
            for v in got { for b in v { hash = hash.rotate_left(7) ^ b as u64; } }
        }}
        println!("SSE shifts: {hash:016x}");
    }
}
fn main() { #[cfg(target_arch = "x86_64")] x86::run(); }
