// AArch64 NEON table lookup (`llvm.aarch64.neon.tbl{1,2,3,4}.*`) and extended
// table lookup (`llvm.aarch64.neon.tbx{1,2,3,4}.*`) across all 256 possible
// byte indices for both 8-byte (`v8i8`) and 16-byte (`v16i8`) results.

#[cfg(target_arch = "aarch64")]
mod neon_tbl {
    use std::arch::aarch64::*;
    use std::hint::black_box;
    use std::mem::transmute;

    fn make_table(offset: u8) -> [u8; 16] {
        std::array::from_fn(|i| offset.wrapping_add((i as u8).wrapping_mul(13)).wrapping_add(7))
    }

    pub fn run() {
        let t0 = black_box(make_table(0x10));
        let t1 = black_box(make_table(0x50));
        let t2 = black_box(make_table(0x90));
        let t3 = black_box(make_table(0xd0));
        let mut flat = [0u8; 64];
        flat[0..16].copy_from_slice(&t0);
        flat[16..32].copy_from_slice(&t1);
        flat[32..48].copy_from_slice(&t2);
        flat[48..64].copy_from_slice(&t3);

        unsafe {
            let v0: uint8x16_t = transmute(t0);
            let v1: uint8x16_t = transmute(t1);
            let v2: uint8x16_t = transmute(t2);
            let v3: uint8x16_t = transmute(t3);

            // Sweep all 256 byte indices in 16-byte chunks.
            for chunk in 0..16usize {
                let idxs16: [u8; 16] = black_box(std::array::from_fn(|i| (chunk * 16 + i) as u8));
                let def16: [u8; 16] = black_box(std::array::from_fn(|i| 0xa0u8.wrapping_add((chunk + i * 3) as u8)));
                let iv16: uint8x16_t = transmute(idxs16);
                let dv16: uint8x16_t = transmute(def16);

                let r1: [u8; 16] = transmute(vqtbl1q_u8(v0, iv16));
                let r2: [u8; 16] = transmute(vqtbl2q_u8(uint8x16x2_t(v0, v1), iv16));
                let r3: [u8; 16] = transmute(vqtbl3q_u8(uint8x16x3_t(v0, v1, v2), iv16));
                let r4: [u8; 16] = transmute(vqtbl4q_u8(uint8x16x4_t(v0, v1, v2, v3), iv16));

                let x1: [u8; 16] = transmute(vqtbx1q_u8(dv16, v0, iv16));
                let x2: [u8; 16] = transmute(vqtbx2q_u8(dv16, uint8x16x2_t(v0, v1), iv16));
                let x3: [u8; 16] = transmute(vqtbx3q_u8(dv16, uint8x16x3_t(v0, v1, v2), iv16));
                let x4: [u8; 16] = transmute(vqtbx4q_u8(dv16, uint8x16x4_t(v0, v1, v2, v3), iv16));

                for i in 0..16 {
                    let k = idxs16[i] as usize;
                    assert_eq!(r1[i], if k < 16 { flat[k] } else { 0 }, "tbl1q idx={k}");
                    assert_eq!(r2[i], if k < 32 { flat[k] } else { 0 }, "tbl2q idx={k}");
                    assert_eq!(r3[i], if k < 48 { flat[k] } else { 0 }, "tbl3q idx={k}");
                    assert_eq!(r4[i], if k < 64 { flat[k] } else { 0 }, "tbl4q idx={k}");
                    assert_eq!(x1[i], if k < 16 { flat[k] } else { def16[i] }, "tbx1q idx={k}");
                    assert_eq!(x2[i], if k < 32 { flat[k] } else { def16[i] }, "tbx2q idx={k}");
                    assert_eq!(x3[i], if k < 48 { flat[k] } else { def16[i] }, "tbx3q idx={k}");
                    assert_eq!(x4[i], if k < 64 { flat[k] } else { def16[i] }, "tbx4q idx={k}");
                }
            }

            // Sweep all 256 byte indices in 8-byte chunks.
            for chunk in 0..32usize {
                let idxs8: [u8; 8] = black_box(std::array::from_fn(|i| (chunk * 8 + i) as u8));
                let def8: [u8; 8] = black_box(std::array::from_fn(|i| 0x55u8.wrapping_add((chunk + i * 5) as u8)));
                let iv8: uint8x8_t = transmute(idxs8);
                let dv8: uint8x8_t = transmute(def8);

                let r1: [u8; 8] = transmute(vqtbl1_u8(v0, iv8));
                let r2: [u8; 8] = transmute(vqtbl2_u8(uint8x16x2_t(v0, v1), iv8));
                let r3: [u8; 8] = transmute(vqtbl3_u8(uint8x16x3_t(v0, v1, v2), iv8));
                let r4: [u8; 8] = transmute(vqtbl4_u8(uint8x16x4_t(v0, v1, v2, v3), iv8));

                let x1: [u8; 8] = transmute(vqtbx1_u8(dv8, v0, iv8));
                let x2: [u8; 8] = transmute(vqtbx2_u8(dv8, uint8x16x2_t(v0, v1), iv8));
                let x3: [u8; 8] = transmute(vqtbx3_u8(dv8, uint8x16x3_t(v0, v1, v2), iv8));
                let x4: [u8; 8] = transmute(vqtbx4_u8(dv8, uint8x16x4_t(v0, v1, v2, v3), iv8));

                for i in 0..8 {
                    let k = idxs8[i] as usize;
                    assert_eq!(r1[i], if k < 16 { flat[k] } else { 0 }, "tbl1 idx={k}");
                    assert_eq!(r2[i], if k < 32 { flat[k] } else { 0 }, "tbl2 idx={k}");
                    assert_eq!(r3[i], if k < 48 { flat[k] } else { 0 }, "tbl3 idx={k}");
                    assert_eq!(r4[i], if k < 64 { flat[k] } else { 0 }, "tbl4 idx={k}");
                    assert_eq!(x1[i], if k < 16 { flat[k] } else { def8[i] }, "tbx1 idx={k}");
                    assert_eq!(x2[i], if k < 32 { flat[k] } else { def8[i] }, "tbx2 idx={k}");
                    assert_eq!(x3[i], if k < 48 { flat[k] } else { def8[i] }, "tbx3 idx={k}");
                    assert_eq!(x4[i], if k < 64 { flat[k] } else { def8[i] }, "tbx4 idx={k}");
                }
            }
        }
        println!("neon_tbl_tbx ok");
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod neon_tbl {
    pub fn run() {}
}

fn main() {
    neon_tbl::run();
}
