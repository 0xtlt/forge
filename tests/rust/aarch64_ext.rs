// CRC32 and crypto extension intrinsics of `core::arch::aarch64` (single
// instructions the backend emits for `__forge_a64_*` calls) and NEON
// intrinsics emulated lane by lane. Output must match LLVM.

#[cfg(target_arch = "aarch64")]
mod ext {
    use std::arch::aarch64::*;
    use std::hint::black_box;

    fn data(n: usize) -> Vec<u8> {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 24) as u8
            })
            .collect()
    }

    #[target_feature(enable = "crc")]
    unsafe fn crc(buf: &[u8]) -> [u32; 8] {
        let mut c = [!0u32; 8];
        for &b in buf {
            c[0] = __crc32b(c[0], b);
            c[4] = __crc32cb(c[4], b);
        }
        for h in buf.chunks_exact(2) {
            let v = u16::from_le_bytes([h[0], h[1]]);
            c[1] = __crc32h(c[1], v);
            c[5] = __crc32ch(c[5], v);
        }
        for w in buf.chunks_exact(4) {
            let v = u32::from_le_bytes(w.try_into().unwrap());
            c[2] = __crc32w(c[2], v);
            c[6] = __crc32cw(c[6], v);
        }
        for d in buf.chunks_exact(8) {
            let v = u64::from_le_bytes(d.try_into().unwrap());
            c[3] = __crc32d(c[3], v);
            c[7] = __crc32cd(c[7], v);
        }
        c
    }

    // A crc call in tail position must not become a branch.
    #[target_feature(enable = "crc")]
    #[inline(never)]
    unsafe fn crc_tail(c: u32, v: u64) -> u32 {
        __crc32d(c, v)
    }

    #[target_feature(enable = "sha2")]
    unsafe fn sha256_rounds(state: &mut [u32; 8], block: &[u8]) {
        unsafe {
            let mut abcd = vld1q_u32(state.as_ptr());
            let mut efgh = vld1q_u32(state.as_ptr().add(4));
            let mut m = [
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr()))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(16)))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(32)))),
                vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(block.as_ptr().add(48)))),
            ];
            for r in 0..16u32 {
                let k = vdupq_n_u32(0x428a_2f98u32.wrapping_mul(r + 1));
                let wk = vaddq_u32(m[(r % 4) as usize], k);
                let prev = abcd;
                abcd = vsha256hq_u32(abcd, efgh, wk);
                efgh = vsha256h2q_u32(efgh, prev, wk);
                let i = (r % 4) as usize;
                let s0 = vsha256su0q_u32(m[i], m[(i + 1) % 4]);
                m[i] = vsha256su1q_u32(s0, m[(i + 2) % 4], m[(i + 3) % 4]);
            }
            vst1q_u32(state.as_mut_ptr(), abcd);
            vst1q_u32(state.as_mut_ptr().add(4), efgh);
        }
    }

    #[target_feature(enable = "sha2")]
    unsafe fn sha1_rounds(state: &mut [u32; 5], block: &[u8]) {
        unsafe {
            let mut abcd = vld1q_u32(state.as_ptr());
            let mut e = state[4];
            let mut m = [
                vreinterpretq_u32_u8(vld1q_u8(block.as_ptr())),
                vreinterpretq_u32_u8(vld1q_u8(block.as_ptr().add(16))),
                vreinterpretq_u32_u8(vld1q_u8(block.as_ptr().add(32))),
                vreinterpretq_u32_u8(vld1q_u8(block.as_ptr().add(48))),
            ];
            for r in 0..12u32 {
                let i = (r % 4) as usize;
                let wk = vaddq_u32(m[i], vdupq_n_u32(0x5a82_7999 + r));
                let e1 = vsha1h_u32(vgetq_lane_u32::<0>(abcd));
                abcd = match r % 3 {
                    0 => vsha1cq_u32(abcd, e, wk),
                    1 => vsha1pq_u32(abcd, e, wk),
                    _ => vsha1mq_u32(abcd, e, wk),
                };
                e = e1;
                let s0 = vsha1su0q_u32(m[i], m[(i + 1) % 4], m[(i + 2) % 4]);
                m[i] = vsha1su1q_u32(s0, m[(i + 3) % 4]);
            }
            vst1q_u32(state.as_mut_ptr(), abcd);
            state[4] = e;
        }
    }

    #[target_feature(enable = "aes")]
    unsafe fn aes(block: &[u8], key: &[u8]) -> ([u8; 16], [u8; 16], u128) {
        unsafe {
            let mut x = vld1q_u8(block.as_ptr());
            let mut y = x;
            for r in 0..10 {
                let k = vld1q_u8(key.as_ptr().add(16 * (r % 3)));
                x = vaesmcq_u8(vaeseq_u8(x, k));
                y = vaesimcq_u8(vaesdq_u8(y, k));
            }
            let (mut a, mut b) = ([0u8; 16], [0u8; 16]);
            vst1q_u8(a.as_mut_ptr(), x);
            vst1q_u8(b.as_mut_ptr(), y);
            let p = u64::from_le_bytes(block[..8].try_into().unwrap());
            let q = u64::from_le_bytes(key[..8].try_into().unwrap());
            (a, b, vmull_p64(p, q))
        }
    }

    #[target_feature(enable = "sha3")]
    unsafe fn sha512_rounds(block: &[u8]) -> [u64; 8] {
        unsafe {
            let w = |i: usize| vld1q_u64(block.as_ptr().add(16 * i) as *const u64);
            let (mut ab, mut cd, mut ef, mut gh) = (w(0), w(1), w(2), w(3));
            let mut m = [w(4), w(5), w(6), w(7)];
            for r in 0..12 {
                let i = r % 4;
                let k = vaddq_u64(m[i], vdupq_n_u64(0x428a_2f98_d728_ae22u64.wrapping_mul(r as u64 + 1)));
                let t = vsha512hq_u64(vaddq_u64(k, gh), vextq_u64::<1>(ef, gh), vextq_u64::<1>(cd, ef));
                gh = vsha512h2q_u64(t, cd, ab);
                cd = vaddq_u64(cd, t);
                m[i] = vsha512su1q_u64(vsha512su0q_u64(m[i], m[(i + 1) % 4]), m[(i + 3) % 4], vextq_u64::<1>(m[(i + 2) % 4], m[(i + 3) % 4]));
                // Keccak-style mixing: eor3, rax1, bcax.
                ab = veor3q_u64(ab, gh, m[i]);
                ef = vrax1q_u64(ef, cd);
                ab = vbcaxq_u64(ab, ef, gh);
                (ab, cd, ef, gh) = (gh, ab, cd, ef);
            }
            let mut out = [0u64; 8];
            for (k, v) in [ab, cd, ef, gh].into_iter().enumerate() {
                vst1q_u64(out.as_mut_ptr().add(2 * k), v);
            }
            out
        }
    }

    // Pairwise widening adds, widening multiply, absolute difference.
    unsafe fn widening(buf: &[u8]) -> ([u16; 8], [u16; 8], [u16; 8], [u8; 16], [i32; 4]) {
        unsafe {
            let (a, b) = (vld1q_u8(buf.as_ptr()), vld1q_u8(buf.as_ptr().add(16)));
            let p = vpaddlq_u8(a);
            let q = vpadalq_u8(p, b);
            let m = vmull_u8(vget_low_u8(a), vget_high_u8(b));
            let d = vabdq_u8(a, b);
            let s = vpaddlq_s16(vreinterpretq_s16_u8(veorq_u8(a, b)));
            let mut o = ([0u16; 8], [0u16; 8], [0u16; 8], [0u8; 16], [0i32; 4]);
            vst1q_u16(o.0.as_mut_ptr(), p);
            vst1q_u16(o.1.as_mut_ptr(), q);
            vst1q_u16(o.2.as_mut_ptr(), m);
            vst1q_u8(o.3.as_mut_ptr(), d);
            vst1q_s32(o.4.as_mut_ptr(), s);
            o
        }
    }

    // Integer NEON operations that are one instruction each.
    unsafe fn neon_int(buf: &[u8]) -> Vec<u64> {
        unsafe {
            let mut out: Vec<u64> = Vec::new();
            let mut put16 = |v: uint8x16_t| {
                let mut b = [0u64; 2];
                vst1q_u8(b.as_mut_ptr() as *mut u8, v);
                out.extend(b);
            };
            let (a, b) = (vld1q_u8(buf.as_ptr()), vld1q_u8(buf.as_ptr().add(16)));
            let (sa, sb) = (vreinterpretq_s8_u8(a), vreinterpretq_s8_u8(b));
            let (a16, b16) = (vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b));
            let (s16a, s16b) = (vreinterpretq_s16_u8(a), vreinterpretq_s16_u8(b));
            let (a32, b32) = (vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b));
            let (s32a, s32b) = (vreinterpretq_s32_u8(a), vreinterpretq_s32_u8(b));
            let (a64, s64a) = (vreinterpretq_u64_u8(a), vreinterpretq_s64_u8(a));
            // Shift counts in range for each lane size.
            let sh8 = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(b, vdupq_n_u8(15)), vdupq_n_u8(8)));
            let sh16 = vreinterpretq_s16_u16(vsubq_u16(vandq_u16(b16, vdupq_n_u16(31)), vdupq_n_u16(16)));
            let sh32 = vreinterpretq_s32_u32(vsubq_u32(vandq_u32(b32, vdupq_n_u32(63)), vdupq_n_u32(32)));
            let sh64 = vreinterpretq_s64_u64(vsubq_u64(vandq_u64(vreinterpretq_u64_u8(b), vdupq_n_u64(127)), vdupq_n_u64(64)));
            put16(vhaddq_u8(a, b));
            put16(vreinterpretq_u8_s8(vhaddq_s8(sa, sb)));
            put16(vreinterpretq_u8_u16(vrhaddq_u16(a16, b16)));
            put16(vreinterpretq_u8_s32(vrhaddq_s32(s32a, s32b)));
            put16(vreinterpretq_u8_s16(vhsubq_s16(s16a, s16b)));
            put16(vreinterpretq_u8_u32(vhsubq_u32(a32, b32)));
            put16(vqaddq_u8(a, b));
            put16(vreinterpretq_u8_s16(vqaddq_s16(s16a, s16b)));
            put16(vreinterpretq_u8_u64(vqsubq_u64(a64, vreinterpretq_u64_u8(b))));
            put16(vreinterpretq_u8_s32(vqsubq_s32(s32a, s32b)));
            put16(vshlq_u8(a, sh8));
            put16(vreinterpretq_u8_s16(vshlq_s16(s16a, sh16)));
            put16(vreinterpretq_u8_s32(vshlq_s32(s32a, sh32)));
            put16(vreinterpretq_u8_u64(vshlq_u64(a64, sh64)));
            put16(vreinterpretq_u8_s64(vshlq_s64(s64a, sh64)));
            put16(vreinterpretq_u8_s8(vqshlq_s8(sa, sh8)));
            put16(vreinterpretq_u8_u32(vqshlq_u32(a32, sh32)));
            put16(vreinterpretq_u8_u16(vrshlq_u16(a16, sh16)));
            put16(vreinterpretq_u8_s64(vrshlq_s64(s64a, sh64)));
            put16(vreinterpretq_u8_s16(vqrshlq_s16(s16a, sh16)));
            put16(vqrshlq_u8(a, sh8));
            put16(vreinterpretq_u8_p8(vmulq_p8(vreinterpretq_p8_u8(a), vreinterpretq_p8_u8(b))));
            put16(vreinterpretq_u8_s8(vabsq_s8(sa)));
            put16(vreinterpretq_u8_s32(vabsq_s32(s32a)));
            put16(vreinterpretq_u8_s16(vqabsq_s16(s16a)));
            put16(vreinterpretq_u8_s8(vqnegq_s8(sa)));
            put16(vreinterpretq_u8_s32(vqnegq_s32(s32a)));
            put16(vreinterpretq_u8_s16(vclsq_s16(s16a)));
            // Narrowing results and 8-byte vectors.
            let lo = vget_low_u8(a);
            let mut out8: Vec<u64> = vec![
                vget_lane_u64::<0>(vreinterpret_u64_s8(vqmovn_s16(s16a))),
                vget_lane_u64::<0>(vreinterpret_u64_s16(vqmovn_s32(s32a))),
                vget_lane_u64::<0>(vreinterpret_u64_u16(vqmovn_u32(a32))),
                vget_lane_u64::<0>(vreinterpret_u64_u32(vqmovn_u64(a64))),
                vget_lane_u64::<0>(vreinterpret_u64_u8(vqmovun_s16(s16b))),
                vget_lane_u64::<0>(vreinterpret_u64_u16(vqmovun_s32(s32b))),
                vget_lane_u64::<0>(vreinterpret_u64_u8(vhadd_u8(lo, vget_high_u8(b)))),
                vget_lane_u64::<0>(vreinterpret_u64_u8(vrhadd_u8(lo, vget_high_u8(a)))),
                vget_lane_u64::<0>(vreinterpret_u64_s16(vshl_s16(vget_low_s16(s16a), vget_low_s16(sh16)))),
                vget_lane_u64::<0>(vreinterpret_u64_s8(vqabs_s8(vget_high_s8(sa)))),
                vget_lane_u64::<0>(vreinterpret_u64_u32(vqsub_u32(vget_low_u32(a32), vget_high_u32(b32)))),
            ];
            out.append(&mut out8);
            // Widening operations on 8-byte halves.
            let mut put16 = |v: uint8x16_t| {
                let mut b = [0u64; 2];
                vst1q_u8(b.as_mut_ptr() as *mut u8, v);
                out.extend(b);
            };
            put16(vreinterpretq_u8_s32(vqdmull_s16(vget_low_s16(s16a), vget_high_s16(s16b))));
            put16(vreinterpretq_u8_s64(vqdmull_s32(vget_low_s32(s32a), vget_low_s32(s32b))));
            put16(vreinterpretq_u8_s16(vmull_s8(vget_low_s8(sa), vget_high_s8(sb))));
            put16(vreinterpretq_u8_u32(vmull_u16(vget_high_u16(a16), vget_low_u16(b16))));
            put16(vreinterpretq_u8_u64(vmull_u32(vget_low_u32(a32), vget_high_u32(b32))));
            put16(vreinterpretq_u8_p16(vmull_p8(vreinterpret_p8_u8(lo), vreinterpret_p8_u8(vget_high_u8(b)))));
            put16(vreinterpretq_u8_u16(vabdl_u8(lo, vget_low_u8(b))));
            put16(vreinterpretq_u8_s32(vabdl_s16(vget_low_s16(s16a), vget_low_s16(s16b))));
            // Consecutive stores of several vectors, at an odd address.
            let mut mem = [0u8; 80];
            vst1q_u16_x2(mem.as_mut_ptr().add(1) as *mut u16, uint16x8x2_t(a16, b16));
            vst1_u8_x3(mem.as_mut_ptr().add(40), uint8x8x3_t(lo, vget_high_u8(a), vget_low_u8(b)));
            out.extend(mem.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())));
            out
        }
    }

    // Rounding doubling multiply-accumulate: updates its first operand.
    #[target_feature(enable = "rdm")]
    unsafe fn rdm(buf: &[u8]) -> [u64; 6] {
        unsafe {
            let (a, b, c) = (vld1q_u8(buf.as_ptr()), vld1q_u8(buf.as_ptr().add(16)), vld1q_u8(buf.as_ptr().add(32)));
            let x = vqrdmlahq_s16(vreinterpretq_s16_u8(a), vreinterpretq_s16_u8(b), vreinterpretq_s16_u8(c));
            let y = vqrdmlshq_s32(vreinterpretq_s32_u8(a), vreinterpretq_s32_u8(b), vreinterpretq_s32_u8(c));
            let z = vqrdmlah_s16(vget_low_s16(x), vget_high_s16(x), vget_low_s16(vreinterpretq_s16_u8(c)));
            let mut out = [0u64; 6];
            vst1q_s16(out.as_mut_ptr() as *mut i16, x);
            vst1q_s32(out.as_mut_ptr().add(2) as *mut i32, y);
            vst1_s16(out.as_mut_ptr().add(4) as *mut i16, z);
            out
        }
    }

    // Float min/max and estimates, narrowing shifts by a constant.
    unsafe fn neon_float(buf: &[u8], fs: &[f32; 8], ds: &[f64; 4]) -> Vec<u64> {
        unsafe {
            let mut out: Vec<u64> = Vec::new();
            let (a, b) = (vld1q_f32(fs.as_ptr()), vld1q_f32(fs.as_ptr().add(4)));
            let (c, d) = (vld1q_f64(ds.as_ptr()), vld1q_f64(ds.as_ptr().add(2)));
            let mut put32 = |v: float32x4_t| {
                let mut x = [0u64; 2];
                vst1q_f32(x.as_mut_ptr() as *mut f32, v);
                out.extend(x);
            };
            put32(vmaxq_f32(a, b));
            put32(vminq_f32(a, b));
            put32(vmaxnmq_f32(a, b));
            put32(vminnmq_f32(a, b));
            put32(vmulxq_f32(a, b));
            put32(vabdq_f32(a, b));
            put32(vrecpsq_f32(a, b));
            put32(vrsqrtsq_f32(a, b));
            put32(vrecpeq_f32(a));
            put32(vrsqrteq_f32(vabsq_f32(b)));
            put32(vcombine_f32(vmax_f32(vget_low_f32(a), vget_high_f32(b)), vmin_f32(vget_high_f32(a), vget_low_f32(b))));
            let mut put64 = |v: float64x2_t| {
                let mut x = [0u64; 2];
                vst1q_f64(x.as_mut_ptr() as *mut f64, v);
                out.extend(x);
            };
            put64(vmaxq_f64(c, d));
            put64(vminq_f64(c, d));
            put64(vmaxnmq_f64(c, d));
            put64(vabdq_f64(c, d));
            put64(vrecpeq_f64(c));
            put64(vrndnq_f64(vmulq_f64(c, vdupq_n_f64(2.5))));
            put64(vrndxq_f64(vmulq_f64(d, vdupq_n_f64(1.5))));
            let mut put32 = |v: float32x4_t| {
                let mut x = [0u64; 2];
                vst1q_f32(x.as_mut_ptr() as *mut f32, v);
                out.extend(x);
            };
            put32(vrndnq_f32(vmulq_f32(a, vdupq_n_f32(0.5))));
            put32(vrndiq_f32(vmulq_f32(b, vdupq_n_f32(2.5))));
            let w = vld1q_u8(buf.as_ptr());
            let (s16, s32, s64) = (vreinterpretq_s16_u8(w), vreinterpretq_s32_u8(w), vreinterpretq_s64_u8(w));
            // Saturating conversions and in-place accumulations.
            let big = vmulq_f32(a, vdupq_n_f32(3.0e9));
            let mut put = |v: uint8x16_t| {
                let mut x = [0u64; 2];
                vst1q_u8(x.as_mut_ptr() as *mut u8, v);
                out.extend(x);
            };
            put(vreinterpretq_u8_u32(vcvtq_u32_f32(big)));
            put(vreinterpretq_u8_s32(vcvtq_s32_f32(big)));
            put(vreinterpretq_u8_u64(vcvtq_u64_f64(vmulq_f64(c, vdupq_n_f64(-1e19)))));
            put(vreinterpretq_u8_s64(vcvtq_s64_f64(vmulq_f64(d, vdupq_n_f64(1e19)))));
            let half = vaddq_f32(vmulq_f32(a, vdupq_n_f32(7.0)), vdupq_n_f32(0.5));
            put(vreinterpretq_u8_u32(vcvtaq_u32_f32(half)));
            put(vreinterpretq_u8_s32(vcvtnq_s32_f32(half)));
            put(vreinterpretq_u8_s32(vcvtmq_s32_f32(half)));
            put(vreinterpretq_u8_u32(vcvtpq_u32_f32(half)));
            put(vreinterpretq_u8_s64(vcvtaq_s64_f64(vmulq_f64(c, vdupq_n_f64(25.0)))));
            put(vreinterpretq_u8_u64(vcvtmq_u64_f64(vmulq_f64(d, vdupq_n_f64(-8.5)))));
            let w2 = vld1q_u8(buf.as_ptr().add(16));
            put(vabaq_u8(w, w2, vmvnq_u8(w)));
            put(vreinterpretq_u8_s16(vabaq_s16(s16, vreinterpretq_s16_u8(w2), vdupq_n_s16(-300))));
            out.extend([
                vget_lane_u64::<0>(vreinterpret_u64_u8(vqshrun_n_s16::<3>(s16))),
                vget_lane_u64::<0>(vreinterpret_u64_u16(vqshrun_n_s32::<16>(s32))),
                vget_lane_u64::<0>(vreinterpret_u64_u16(vqrshrun_n_s32::<9>(s32))),
                vget_lane_u64::<0>(vreinterpret_u64_s8(vqshrn_n_s16::<1>(s16))),
                vget_lane_u64::<0>(vreinterpret_u64_u16(vqshrn_n_u32::<7>(vreinterpretq_u32_u8(w)))),
                vget_lane_u64::<0>(vreinterpret_u64_s32(vqrshrn_n_s64::<32>(s64))),
                vget_lane_u64::<0>(vreinterpret_u64_u8(vqrshrn_n_u16::<8>(vreinterpretq_u16_u8(w)))),
                vget_lane_u64::<0>(vreinterpret_u64_u16(vrshrn_n_u32::<5>(vreinterpretq_u32_u8(w)))),
            ]);
            out
        }
    }

    pub fn run() {
        if !(std::arch::is_aarch64_feature_detected!("crc")
            && std::arch::is_aarch64_feature_detected!("sha2")
            && std::arch::is_aarch64_feature_detected!("aes"))
        {
            println!("no crc/sha2/aes");
            return;
        }
        let buf = black_box(data(1 << 12));
        for n in [0, 1, 7, 8, 63, 64, 1000, 4096] {
            let c = unsafe { crc(&buf[..n]) };
            println!("crc {n}: {c:08x?}");
        }
        println!("crc tail: {:08x}", unsafe { crc_tail(black_box(0xdead_beef), black_box(0x0123_4567_89ab_cdef)) });
        let mut s = [0x6a09_e667u32, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19];
        for block in buf.chunks_exact(64).take(8) {
            unsafe { sha256_rounds(&mut s, block) };
        }
        println!("sha256 rounds: {s:08x?}");
        let mut s1 = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476, 0xc3d2_e1f0];
        for block in buf.chunks_exact(64).take(8) {
            unsafe { sha1_rounds(&mut s1, block) };
        }
        println!("sha1 rounds: {s1:08x?}");
        if std::arch::is_aarch64_feature_detected!("sha3") {
            for i in 0..3 {
                println!("sha512 rounds: {:016x?}", unsafe { sha512_rounds(&buf[128 * i..]) });
            }
        }
        for i in 0..3 {
            println!("widening: {:?}", unsafe { widening(&buf[200 + 32 * i..]) });
        }
        for i in 0..4 {
            println!("neon: {:016x?}", unsafe { neon_int(&buf[600 + 32 * i..]) });
        }
        // Saturation and sign edge cases.
        let mut edge = [0u8; 32];
        for (k, v) in [0x80u8, 0x7f, 0xff, 0x00, 0x01, 0x81, 0xfe, 0x40].into_iter().cycle().take(32).enumerate() {
            edge[k] = if k % 3 == 0 { v } else { !v };
        }
        println!("neon edge: {:016x?}", unsafe { neon_int(&edge) });
        if std::arch::is_aarch64_feature_detected!("rdm") {
            println!("rdm: {:016x?} {:016x?}", unsafe { rdm(&buf[300..]) }, unsafe { rdm(&buf[700..]) });
        }
        let fs = [1.5f32, -0.0, f32::NAN, 1e30, 0.0, -2.25, 3.0, f32::INFINITY];
        let ds = [0.1f64, f64::NAN, 0.3, -7.5];
        for i in 0..3 {
            println!("neon float: {:016x?}", unsafe { neon_float(black_box(&buf[900 + 16 * i..]), black_box(&fs), black_box(&ds)) });
        }
        println!("neon float edge: {:016x?}", unsafe { neon_float(&edge, black_box(&[4.0, 0.25, -1.0, 9.0, 4.0, 8.0, -3.0, 0.5]), black_box(&ds)) });
        for i in 0..4 {
            let (a, b, p) = unsafe { aes(&buf[64 * i..], &buf[1024 + 48 * i..]) };
            println!("aes {i}: {a:02x?} {b:02x?} {p:032x}");
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod ext {
    pub fn run() {}
}

fn main() {
    ext::run();
}
