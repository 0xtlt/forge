#![feature(link_llvm_intrinsics, simd_ffi)]
#![allow(internal_features, improper_ctypes)]
// AArch64 NEON shift-left-and-insert (`llvm.aarch64.neon.vsli.*`) and
// shift-right-and-insert (`llvm.aarch64.neon.vsri.*`) across every standard
// NEON vector shape and scalar i64, checked against a pure scalar oracle.

#[cfg(target_arch = "aarch64")]
mod neon_si {
    use std::arch::aarch64::*;
    use std::hint::black_box;
    use std::mem::transmute;

    unsafe extern "llvm-intrinsic" {
        #[link_name = "llvm.aarch64.neon.vsri.v8i8"]
        fn llvm_vsri_v8i8(dst: int8x8_t, src: int8x8_t, imm: i32) -> int8x8_t;
        #[link_name = "llvm.aarch64.neon.vsri.v16i8"]
        fn llvm_vsri_v16i8(dst: int8x16_t, src: int8x16_t, imm: i32) -> int8x16_t;
        #[link_name = "llvm.aarch64.neon.vsri.v4i16"]
        fn llvm_vsri_v4i16(dst: int16x4_t, src: int16x4_t, imm: i32) -> int16x4_t;
        #[link_name = "llvm.aarch64.neon.vsri.v8i16"]
        fn llvm_vsri_v8i16(dst: int16x8_t, src: int16x8_t, imm: i32) -> int16x8_t;
        #[link_name = "llvm.aarch64.neon.vsri.v2i32"]
        fn llvm_vsri_v2i32(dst: int32x2_t, src: int32x2_t, imm: i32) -> int32x2_t;
        #[link_name = "llvm.aarch64.neon.vsri.v4i32"]
        fn llvm_vsri_v4i32(dst: int32x4_t, src: int32x4_t, imm: i32) -> int32x4_t;
        #[link_name = "llvm.aarch64.neon.vsri.v1i64"]
        fn llvm_vsri_v1i64(dst: int64x1_t, src: int64x1_t, imm: i32) -> int64x1_t;
        #[link_name = "llvm.aarch64.neon.vsri.v2i64"]
        fn llvm_vsri_v2i64(dst: int64x2_t, src: int64x2_t, imm: i32) -> int64x2_t;
    }

    fn oracle_sli(dst: u64, src: u64, width: u32, imm: u32) -> u64 {
        let mask = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
        let keep = if imm == 0 { 0 } else { (1u64 << imm) - 1 };
        ((dst & keep) | ((src << imm) & mask)) & mask
    }

    fn oracle_sri(dst: u64, src: u64, width: u32, imm: u32) -> u64 {
        let mask = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
        if imm == width {
            return dst & mask;
        }
        let low = (1u64 << (width - imm)) - 1;
        let keep = (!low) & mask;
        ((dst & keep) | ((src & mask) >> imm)) & mask
    }

    fn check_lanes<const N: usize>(
        name: &str,
        left: bool,
        width: u32,
        imm: u32,
        dst: [u64; N],
        src: [u64; N],
        got: [u64; N],
    ) {
        for i in 0..N {
            let want = if left {
                oracle_sli(dst[i], src[i], width, imm)
            } else {
                oracle_sri(dst[i], src[i], width, imm)
            };
            assert_eq!(got[i], want, "{name} imm={imm} lane={i}: dst={:#x} src={:#x}", dst[i], src[i]);
        }
    }

    pub fn run() {
        let a_bytes: [u8; 16] = black_box([
            0xa5, 0x5a, 0xff, 0x00, 0x81, 0x7e, 0x13, 0xec, 0xde, 0xad, 0xbe, 0xef, 0x01, 0x80, 0xfe, 0x7f,
        ]);
        let b_bytes: [u8; 16] = black_box([
            0x3c, 0xc3, 0x96, 0x69, 0xff, 0x00, 0x80, 0x01, 0xfe, 0x7f, 0x55, 0xaa, 0xca, 0xfe, 0xba, 0xbe,
        ]);

        unsafe {
            // v8i8
            let a8: uint8x8_t = transmute(<[u8; 8]>::try_from(&a_bytes[..8]).unwrap());
            let b8: uint8x8_t = transmute(<[u8; 8]>::try_from(&b_bytes[..8]).unwrap());
            let da8: [u64; 8] = std::array::from_fn(|i| a_bytes[i] as u64);
            let sb8: [u64; 8] = std::array::from_fn(|i| b_bytes[i] as u64);
            macro_rules! chk_v8i8 {
                ($($n:literal),+) => {$(
                    let g: [u8; 8] = transmute(vsli_n_u8::<$n>(black_box(a8), black_box(b8)));
                    check_lanes("vsli_n_u8", true, 8, $n, da8, sb8, g.map(u64::from));
                )+};
            }
            chk_v8i8!(0, 1, 3, 7);
            macro_rules! chk_v8i8_r {
                ($($n:literal),+) => {$(
                    let g: [u8; 8] = transmute(llvm_vsri_v8i8(black_box(transmute(a8)), black_box(transmute(b8)), $n));
                    check_lanes("vsri_v8i8", false, 8, $n, da8, sb8, g.map(u64::from));
                )+};
            }
            chk_v8i8_r!(1, 4, 8);

            // v16i8 (also check live operands & dst == src aliasing)
            let a16b: uint8x16_t = transmute(a_bytes);
            let b16b: uint8x16_t = transmute(b_bytes);
            let da16b: [u64; 16] = a_bytes.map(u64::from);
            let sb16b: [u64; 16] = b_bytes.map(u64::from);
            macro_rules! chk_v16i8 {
                ($($n:literal),+) => {$(
                    let r = vsliq_n_u8::<$n>(black_box(a16b), black_box(b16b));
                    let g: [u8; 16] = transmute(r);
                    check_lanes("vsliq_n_u8", true, 8, $n, da16b, sb16b, g.map(u64::from));
                    // Verify live inputs preserved after tied op.
                    let chk_a: [u8; 16] = transmute(a16b);
                    let chk_b: [u8; 16] = transmute(b16b);
                    assert_eq!(chk_a, a_bytes);
                    assert_eq!(chk_b, b_bytes);
                )+};
            }
            chk_v16i8!(0, 1, 2, 4, 6, 7);
            let alias_r: [u8; 16] = transmute(vsliq_n_u8::<3>(black_box(a16b), black_box(a16b)));
            check_lanes("vsliq_n_u8_alias", true, 8, 3, da16b, da16b, alias_r.map(u64::from));
            macro_rules! chk_v16i8_r {
                ($($n:literal),+) => {$(
                    let g: [u8; 16] = transmute(llvm_vsri_v16i8(black_box(transmute(a16b)), black_box(transmute(b16b)), $n));
                    check_lanes("vsri_v16i8", false, 8, $n, da16b, sb16b, g.map(u64::from));
                )+};
            }
            chk_v16i8_r!(1, 3, 7, 8);

            // v4i16
            let a4h_arr: [u16; 4] = transmute(<[u8; 8]>::try_from(&a_bytes[..8]).unwrap());
            let b4h_arr: [u16; 4] = transmute(<[u8; 8]>::try_from(&b_bytes[..8]).unwrap());
            let a4h: uint16x4_t = transmute(a4h_arr);
            let b4h: uint16x4_t = transmute(b4h_arr);
            macro_rules! chk_v4i16 {
                ($($n:literal),+) => {$(
                    let g: [u16; 4] = transmute(vsli_n_u16::<$n>(black_box(a4h), black_box(b4h)));
                    check_lanes("vsli_n_u16", true, 16, $n, a4h_arr.map(u64::from), b4h_arr.map(u64::from), g.map(u64::from));
                )+};
            }
            chk_v4i16!(0, 1, 9, 15);
            macro_rules! chk_v4i16_r {
                ($($n:literal),+) => {$(
                    let g: [u16; 4] = transmute(llvm_vsri_v4i16(black_box(transmute(a4h)), black_box(transmute(b4h)), $n));
                    check_lanes("vsri_v4i16", false, 16, $n, a4h_arr.map(u64::from), b4h_arr.map(u64::from), g.map(u64::from));
                )+};
            }
            chk_v4i16_r!(1, 7, 16);

            // v8i16
            let a8h_arr: [u16; 8] = transmute(a_bytes);
            let b8h_arr: [u16; 8] = transmute(b_bytes);
            let a8h: uint16x8_t = transmute(a8h_arr);
            let b8h: uint16x8_t = transmute(b8h_arr);
            macro_rules! chk_v8i16 {
                ($($n:literal),+) => {$(
                    let g: [u16; 8] = transmute(vsliq_n_u16::<$n>(black_box(a8h), black_box(b8h)));
                    check_lanes("vsliq_n_u16", true, 16, $n, a8h_arr.map(u64::from), b8h_arr.map(u64::from), g.map(u64::from));
                )+};
            }
            chk_v8i16!(0, 1, 8, 15);
            macro_rules! chk_v8i16_r {
                ($($n:literal),+) => {$(
                    let g: [u16; 8] = transmute(llvm_vsri_v8i16(black_box(transmute(a8h)), black_box(transmute(b8h)), $n));
                    check_lanes("vsri_v8i16", false, 16, $n, a8h_arr.map(u64::from), b8h_arr.map(u64::from), g.map(u64::from));
                )+};
            }
            chk_v8i16_r!(1, 11, 16);

            // v2i32
            let a2s_arr: [u32; 2] = transmute(<[u8; 8]>::try_from(&a_bytes[..8]).unwrap());
            let b2s_arr: [u32; 2] = transmute(<[u8; 8]>::try_from(&b_bytes[..8]).unwrap());
            let a2s: uint32x2_t = transmute(a2s_arr);
            let b2s: uint32x2_t = transmute(b2s_arr);
            macro_rules! chk_v2i32 {
                ($($n:literal),+) => {$(
                    let g: [u32; 2] = transmute(vsli_n_u32::<$n>(black_box(a2s), black_box(b2s)));
                    check_lanes("vsli_n_u32", true, 32, $n, a2s_arr.map(u64::from), b2s_arr.map(u64::from), g.map(u64::from));
                )+};
            }
            chk_v2i32!(0, 1, 17, 31);
            macro_rules! chk_v2i32_r {
                ($($n:literal),+) => {$(
                    let g: [u32; 2] = transmute(llvm_vsri_v2i32(black_box(transmute(a2s)), black_box(transmute(b2s)), $n));
                    check_lanes("vsri_v2i32", false, 32, $n, a2s_arr.map(u64::from), b2s_arr.map(u64::from), g.map(u64::from));
                )+};
            }
            chk_v2i32_r!(1, 19, 32);

            // v4i32
            let a4s_arr: [u32; 4] = transmute(a_bytes);
            let b4s_arr: [u32; 4] = transmute(b_bytes);
            let a4s: uint32x4_t = transmute(a4s_arr);
            let b4s: uint32x4_t = transmute(b4s_arr);
            macro_rules! chk_v4i32 {
                ($($n:literal),+) => {$(
                    let g: [u32; 4] = transmute(vsliq_n_u32::<$n>(black_box(a4s), black_box(b4s)));
                    check_lanes("vsliq_n_u32", true, 32, $n, a4s_arr.map(u64::from), b4s_arr.map(u64::from), g.map(u64::from));
                )+};
            }
            chk_v4i32!(0, 1, 16, 31);
            macro_rules! chk_v4i32_r {
                ($($n:literal),+) => {$(
                    let g: [u32; 4] = transmute(llvm_vsri_v4i32(black_box(transmute(a4s)), black_box(transmute(b4s)), $n));
                    check_lanes("vsri_v4i32", false, 32, $n, a4s_arr.map(u64::from), b4s_arr.map(u64::from), g.map(u64::from));
                )+};
            }
            chk_v4i32_r!(1, 13, 32);

            // v1i64 and vslid/vsrid_n_u64
            let a1d_val = u64::from_le_bytes(a_bytes[..8].try_into().unwrap());
            let b1d_val = u64::from_le_bytes(b_bytes[..8].try_into().unwrap());
            let a1d: uint64x1_t = transmute(a1d_val);
            let b1d: uint64x1_t = transmute(b1d_val);
            macro_rules! chk_v1i64 {
                ($($n:literal),+) => {$(
                    let g: u64 = transmute(vsli_n_u64::<$n>(black_box(a1d), black_box(b1d)));
                    check_lanes("vsli_n_u64", true, 64, $n, [a1d_val], [b1d_val], [g]);
                    let gd = vslid_n_u64::<$n>(black_box(a1d_val), black_box(b1d_val));
                    check_lanes("vslid_n_u64", true, 64, $n, [a1d_val], [b1d_val], [gd]);
                )+};
            }
            chk_v1i64!(0, 1, 31, 63);
            macro_rules! chk_v1i64_r {
                ($($n:literal),+) => {$(
                    let g: u64 = transmute(llvm_vsri_v1i64(black_box(transmute(a1d)), black_box(transmute(b1d)), $n));
                    check_lanes("vsri_v1i64", false, 64, $n, [a1d_val], [b1d_val], [g]);
                    let gd = vsrid_n_u64::<$n>(black_box(a1d_val), black_box(b1d_val));
                    check_lanes("vsrid_n_u64", false, 64, $n, [a1d_val], [b1d_val], [gd]);
                )+};
            }
            chk_v1i64_r!(1, 37, 64);

            // v2i64
            let a2d_arr: [u64; 2] = transmute(a_bytes);
            let b2d_arr: [u64; 2] = transmute(b_bytes);
            let a2d: uint64x2_t = transmute(a2d_arr);
            let b2d: uint64x2_t = transmute(b2d_arr);
            macro_rules! chk_v2i64 {
                ($($n:literal),+) => {$(
                    let g: [u64; 2] = transmute(vsliq_n_u64::<$n>(black_box(a2d), black_box(b2d)));
                    check_lanes("vsliq_n_u64", true, 64, $n, a2d_arr, b2d_arr, g);
                )+};
            }
            chk_v2i64!(0, 1, 33, 63);
            macro_rules! chk_v2i64_r {
                ($($n:literal),+) => {$(
                    let g: [u64; 2] = transmute(llvm_vsri_v2i64(black_box(transmute(a2d)), black_box(transmute(b2d)), $n));
                    check_lanes("vsri_v2i64", false, 64, $n, a2d_arr, b2d_arr, g);
                )+};
            }
            chk_v2i64_r!(1, 41, 64);
        }
        println!("neon_shift_insert ok");
    }
}

#[cfg(not(target_arch = "aarch64"))]
mod neon_si {
    pub fn run() {}
}

fn main() {
    neon_si::run();
}
