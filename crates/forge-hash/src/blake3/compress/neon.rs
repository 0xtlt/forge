use super::{Cv, CHUNK, CHUNK_END, CHUNK_START, IV, ORDER};
use core::arch::aarch64::*;

#[target_feature(enable = "neon")]
pub(super) unsafe fn hash4(key: &Cv, flags: u32, counter: u64, data: &[u8; 4 * CHUNK]) -> [Cv; 4] {
    // SAFETY: NEON was checked by the dispatcher. Each vector load or
    // store covers exactly four words of a block, counter array or CV.
    unsafe {
        let transpose = |x: [uint32x4_t; 4]| {
            let a = vzip1q_u32(x[0], x[1]);
            let b = vzip2q_u32(x[0], x[1]);
            let c = vzip1q_u32(x[2], x[3]);
            let d = vzip2q_u32(x[2], x[3]);
            [
                vcombine_u32(vget_low_u32(a), vget_low_u32(c)),
                vcombine_u32(vget_high_u32(a), vget_high_u32(c)),
                vcombine_u32(vget_low_u32(b), vget_low_u32(d)),
                vcombine_u32(vget_high_u32(b), vget_high_u32(d)),
            ]
        };
        let r16 = |v| vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(v)));
        let r12 = |v| vsliq_n_u32::<20>(vshrq_n_u32::<12>(v), v);
        let r8 = |v| vsliq_n_u32::<24>(vshrq_n_u32::<8>(v), v);
        let r7 = |v| vsliq_n_u32::<25>(vshrq_n_u32::<7>(v), v);
        let load = |i: usize| {
            let mut words = [vdupq_n_u32(0); 16];
            for j in 0..4 {
                let rows = core::array::from_fn(|lane| {
                    let offset = lane * CHUNK + i * 64 + j * 16;
                    vreinterpretq_u32_u8(vld1q_u8(data.as_ptr().add(offset)))
                });
                words[j * 4..j * 4 + 4].copy_from_slice(&transpose(rows));
            }
            words
        };
        let counters = |shift: u32| {
            let c: [u32; 4] = core::array::from_fn(|i| ((counter + i as u64) >> shift) as u32);
            vld1q_u32(c.as_ptr())
        };
        let lo = counters(0);
        let hi = counters(32);
        let cv = hash_lanes!(
            key,
            flags,
            lo,
            hi,
            load,
            |x| vdupq_n_u32(x),
            vaddq_u32,
            veorq_u32,
            r16,
            r12,
            r8,
            r7
        );
        let mut out = [[0; 8]; 4];
        for (j, group) in cv.chunks_exact(4).enumerate() {
            for (row, value) in out.iter_mut().zip(transpose(group.try_into().unwrap())) {
                vst1q_u32(row.as_mut_ptr().add(4 * j), value);
            }
        }
        out
    }
}
