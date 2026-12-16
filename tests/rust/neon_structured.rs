#![feature(link_llvm_intrinsics, simd_ffi)]
#![allow(internal_features, improper_ctypes)]
// Structured memory operations: independent lane expectations and guard values.
#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;
    use std::hint::black_box;

    macro_rules! check {
    ($load:ident, $store:ident, $ty:ty, $lanes:expr, $n:expr, $interleaved:expr, [$($field:tt),+]) => {{
        // Offset one element to exercise pointers without vector alignment.
        let input: Vec<$ty> = (0..($lanes * $n + 2)).map(|i| (i as i64 - 19) as $ty).collect();
        let ptr = black_box(input.as_ptr().add(1));
        let vectors = $load(ptr);
        $(
            let actual: [$ty; $lanes] = std::mem::transmute(vectors.$field);
            for i in 0..$lanes {
                let index = if $interleaved { i * $n + $field } else { $field * $lanes + i };
                assert_eq!(actual[i], input[1 + index], "{} field {} lane {}", stringify!($load), $field, i);
            }
            println!("{} {} {:?}", stringify!($load), $field, actual);
        )+
        // Store independently constructed vectors, so inverse bugs cannot cancel.
        let mut expected = input.clone();
        $({
            let lanes: [$ty; $lanes] = std::array::from_fn(|i| (i * 3 + $field * 29) as $ty);
            let mut vectors = vectors;
            vectors.$field = std::mem::transmute(lanes);
            // Each pass also tests untouched fields from the loaded tuple.
            let mut output = vec![117 as $ty; $lanes * $n + 2];
            $store(black_box(output.as_mut_ptr().add(1)), black_box(vectors));
            expected.copy_from_slice(&input);
            for i in 0..$lanes {
                let index = if $interleaved { i * $n + $field } else { $field * $lanes + i };
                expected[1 + index] = lanes[i];
            }
            assert_eq!(&output[1..output.len()-1], &expected[1..expected.len()-1]);
            assert_eq!(output[0], 117 as $ty);
            assert_eq!(output[output.len()-1], 117 as $ty);
        })+
    }};
}

    // Current stdarch implements integer stores using shuffles. Exercise the
    // LLVM store entry points directly as well, for callers using those symbols.
    unsafe extern "llvm-intrinsic" {
        #[link_name = "llvm.aarch64.neon.st2.v8i8.p0"]
        fn st2(a: int8x8_t, b: int8x8_t, ptr: *mut i8);
        #[link_name = "llvm.aarch64.neon.st3.v4f32.p0"]
        fn st3(a: float32x4_t, b: float32x4_t, c: float32x4_t, ptr: *mut f32);
        #[link_name = "llvm.aarch64.neon.st4.v2i64.p0"]
        fn st4(a: uint64x2_t, b: uint64x2_t, c: uint64x2_t, d: uint64x2_t, ptr: *mut u64);
    }
    unsafe fn store2(ptr: *mut i8, v: int8x8x2_t) {
        unsafe { st2(v.0, v.1, ptr) }
    }
    unsafe fn store3(ptr: *mut f32, v: float32x4x3_t) {
        unsafe { st3(v.0, v.1, v.2, ptr) }
    }
    unsafe fn store4(ptr: *mut u64, v: uint64x2x4_t) {
        unsafe { st4(v.0, v.1, v.2, v.3, ptr) }
    }

    pub fn run() {
        unsafe {
            check!(vld2_s8, store2, i8, 8, 2, true, [0, 1]);
            check!(vld3q_f32, store3, f32, 4, 3, true, [0, 1, 2]);
            check!(vld4q_u64, store4, u64, 2, 4, true, [0, 1, 2, 3]);
            let bits = black_box([
                0x80000000u32,
                0x7fc12345,
                0x7f800000,
                0xff800000,
                1,
                0x7f812345,
                0,
                0xffffffff,
            ]);
            let v = vld2q_f32(bits.as_ptr().cast());
            let a: [u32; 4] = std::mem::transmute(v.0);
            let b: [u32; 4] = std::mem::transmute(v.1);
            assert_eq!(a, [bits[0], bits[2], bits[4], bits[6]]);
            assert_eq!(b, [bits[1], bits[3], bits[5], bits[7]]);
            println!("float bits {a:x?} {b:x?}");
            check!(vld2_s8, vst2_s8, i8, 8, 2, true, [0, 1]);
            check!(vld1_s8_x2, vst1_s8_x2, i8, 8, 2, false, [0, 1]);
            check!(vld3_s8, vst3_s8, i8, 8, 3, true, [0, 1, 2]);
            check!(vld1_s8_x3, vst1_s8_x3, i8, 8, 3, false, [0, 1, 2]);
            check!(vld4_s8, vst4_s8, i8, 8, 4, true, [0, 1, 2, 3]);
            check!(vld1_s8_x4, vst1_s8_x4, i8, 8, 4, false, [0, 1, 2, 3]);
            check!(vld2q_s8, vst2q_s8, i8, 16, 2, true, [0, 1]);
            check!(vld1q_s8_x2, vst1q_s8_x2, i8, 16, 2, false, [0, 1]);
            check!(vld3q_s8, vst3q_s8, i8, 16, 3, true, [0, 1, 2]);
            check!(vld1q_s8_x3, vst1q_s8_x3, i8, 16, 3, false, [0, 1, 2]);
            check!(vld4q_s8, vst4q_s8, i8, 16, 4, true, [0, 1, 2, 3]);
            check!(vld1q_s8_x4, vst1q_s8_x4, i8, 16, 4, false, [0, 1, 2, 3]);
            check!(vld2_u8, vst2_u8, u8, 8, 2, true, [0, 1]);
            check!(vld1_u8_x2, vst1_u8_x2, u8, 8, 2, false, [0, 1]);
            check!(vld3_u8, vst3_u8, u8, 8, 3, true, [0, 1, 2]);
            check!(vld1_u8_x3, vst1_u8_x3, u8, 8, 3, false, [0, 1, 2]);
            check!(vld4_u8, vst4_u8, u8, 8, 4, true, [0, 1, 2, 3]);
            check!(vld1_u8_x4, vst1_u8_x4, u8, 8, 4, false, [0, 1, 2, 3]);
            check!(vld2q_u8, vst2q_u8, u8, 16, 2, true, [0, 1]);
            check!(vld1q_u8_x2, vst1q_u8_x2, u8, 16, 2, false, [0, 1]);
            check!(vld3q_u8, vst3q_u8, u8, 16, 3, true, [0, 1, 2]);
            check!(vld1q_u8_x3, vst1q_u8_x3, u8, 16, 3, false, [0, 1, 2]);
            check!(vld4q_u8, vst4q_u8, u8, 16, 4, true, [0, 1, 2, 3]);
            check!(vld1q_u8_x4, vst1q_u8_x4, u8, 16, 4, false, [0, 1, 2, 3]);
            check!(vld2_s16, vst2_s16, i16, 4, 2, true, [0, 1]);
            check!(vld1_s16_x2, vst1_s16_x2, i16, 4, 2, false, [0, 1]);
            check!(vld3_s16, vst3_s16, i16, 4, 3, true, [0, 1, 2]);
            check!(vld1_s16_x3, vst1_s16_x3, i16, 4, 3, false, [0, 1, 2]);
            check!(vld4_s16, vst4_s16, i16, 4, 4, true, [0, 1, 2, 3]);
            check!(vld1_s16_x4, vst1_s16_x4, i16, 4, 4, false, [0, 1, 2, 3]);
            check!(vld2q_s16, vst2q_s16, i16, 8, 2, true, [0, 1]);
            check!(vld1q_s16_x2, vst1q_s16_x2, i16, 8, 2, false, [0, 1]);
            check!(vld3q_s16, vst3q_s16, i16, 8, 3, true, [0, 1, 2]);
            check!(vld1q_s16_x3, vst1q_s16_x3, i16, 8, 3, false, [0, 1, 2]);
            check!(vld4q_s16, vst4q_s16, i16, 8, 4, true, [0, 1, 2, 3]);
            check!(vld1q_s16_x4, vst1q_s16_x4, i16, 8, 4, false, [0, 1, 2, 3]);
            check!(vld2_u16, vst2_u16, u16, 4, 2, true, [0, 1]);
            check!(vld1_u16_x2, vst1_u16_x2, u16, 4, 2, false, [0, 1]);
            check!(vld3_u16, vst3_u16, u16, 4, 3, true, [0, 1, 2]);
            check!(vld1_u16_x3, vst1_u16_x3, u16, 4, 3, false, [0, 1, 2]);
            check!(vld4_u16, vst4_u16, u16, 4, 4, true, [0, 1, 2, 3]);
            check!(vld1_u16_x4, vst1_u16_x4, u16, 4, 4, false, [0, 1, 2, 3]);
            check!(vld2q_u16, vst2q_u16, u16, 8, 2, true, [0, 1]);
            check!(vld1q_u16_x2, vst1q_u16_x2, u16, 8, 2, false, [0, 1]);
            check!(vld3q_u16, vst3q_u16, u16, 8, 3, true, [0, 1, 2]);
            check!(vld1q_u16_x3, vst1q_u16_x3, u16, 8, 3, false, [0, 1, 2]);
            check!(vld4q_u16, vst4q_u16, u16, 8, 4, true, [0, 1, 2, 3]);
            check!(vld1q_u16_x4, vst1q_u16_x4, u16, 8, 4, false, [0, 1, 2, 3]);
            check!(vld2_s32, vst2_s32, i32, 2, 2, true, [0, 1]);
            check!(vld1_s32_x2, vst1_s32_x2, i32, 2, 2, false, [0, 1]);
            check!(vld3_s32, vst3_s32, i32, 2, 3, true, [0, 1, 2]);
            check!(vld1_s32_x3, vst1_s32_x3, i32, 2, 3, false, [0, 1, 2]);
            check!(vld4_s32, vst4_s32, i32, 2, 4, true, [0, 1, 2, 3]);
            check!(vld1_s32_x4, vst1_s32_x4, i32, 2, 4, false, [0, 1, 2, 3]);
            check!(vld2q_s32, vst2q_s32, i32, 4, 2, true, [0, 1]);
            check!(vld1q_s32_x2, vst1q_s32_x2, i32, 4, 2, false, [0, 1]);
            check!(vld3q_s32, vst3q_s32, i32, 4, 3, true, [0, 1, 2]);
            check!(vld1q_s32_x3, vst1q_s32_x3, i32, 4, 3, false, [0, 1, 2]);
            check!(vld4q_s32, vst4q_s32, i32, 4, 4, true, [0, 1, 2, 3]);
            check!(vld1q_s32_x4, vst1q_s32_x4, i32, 4, 4, false, [0, 1, 2, 3]);
            check!(vld2_u32, vst2_u32, u32, 2, 2, true, [0, 1]);
            check!(vld1_u32_x2, vst1_u32_x2, u32, 2, 2, false, [0, 1]);
            check!(vld3_u32, vst3_u32, u32, 2, 3, true, [0, 1, 2]);
            check!(vld1_u32_x3, vst1_u32_x3, u32, 2, 3, false, [0, 1, 2]);
            check!(vld4_u32, vst4_u32, u32, 2, 4, true, [0, 1, 2, 3]);
            check!(vld1_u32_x4, vst1_u32_x4, u32, 2, 4, false, [0, 1, 2, 3]);
            check!(vld2q_u32, vst2q_u32, u32, 4, 2, true, [0, 1]);
            check!(vld1q_u32_x2, vst1q_u32_x2, u32, 4, 2, false, [0, 1]);
            check!(vld3q_u32, vst3q_u32, u32, 4, 3, true, [0, 1, 2]);
            check!(vld1q_u32_x3, vst1q_u32_x3, u32, 4, 3, false, [0, 1, 2]);
            check!(vld4q_u32, vst4q_u32, u32, 4, 4, true, [0, 1, 2, 3]);
            check!(vld1q_u32_x4, vst1q_u32_x4, u32, 4, 4, false, [0, 1, 2, 3]);
            check!(vld2_s64, vst2_s64, i64, 1, 2, true, [0, 1]);
            check!(vld1_s64_x2, vst1_s64_x2, i64, 1, 2, false, [0, 1]);
            check!(vld3_s64, vst3_s64, i64, 1, 3, true, [0, 1, 2]);
            check!(vld1_s64_x3, vst1_s64_x3, i64, 1, 3, false, [0, 1, 2]);
            check!(vld4_s64, vst4_s64, i64, 1, 4, true, [0, 1, 2, 3]);
            check!(vld1_s64_x4, vst1_s64_x4, i64, 1, 4, false, [0, 1, 2, 3]);
            check!(vld2q_s64, vst2q_s64, i64, 2, 2, true, [0, 1]);
            check!(vld1q_s64_x2, vst1q_s64_x2, i64, 2, 2, false, [0, 1]);
            check!(vld3q_s64, vst3q_s64, i64, 2, 3, true, [0, 1, 2]);
            check!(vld1q_s64_x3, vst1q_s64_x3, i64, 2, 3, false, [0, 1, 2]);
            check!(vld4q_s64, vst4q_s64, i64, 2, 4, true, [0, 1, 2, 3]);
            check!(vld1q_s64_x4, vst1q_s64_x4, i64, 2, 4, false, [0, 1, 2, 3]);
            check!(vld2_u64, vst2_u64, u64, 1, 2, true, [0, 1]);
            check!(vld1_u64_x2, vst1_u64_x2, u64, 1, 2, false, [0, 1]);
            check!(vld3_u64, vst3_u64, u64, 1, 3, true, [0, 1, 2]);
            check!(vld1_u64_x3, vst1_u64_x3, u64, 1, 3, false, [0, 1, 2]);
            check!(vld4_u64, vst4_u64, u64, 1, 4, true, [0, 1, 2, 3]);
            check!(vld1_u64_x4, vst1_u64_x4, u64, 1, 4, false, [0, 1, 2, 3]);
            check!(vld2q_u64, vst2q_u64, u64, 2, 2, true, [0, 1]);
            check!(vld1q_u64_x2, vst1q_u64_x2, u64, 2, 2, false, [0, 1]);
            check!(vld3q_u64, vst3q_u64, u64, 2, 3, true, [0, 1, 2]);
            check!(vld1q_u64_x3, vst1q_u64_x3, u64, 2, 3, false, [0, 1, 2]);
            check!(vld4q_u64, vst4q_u64, u64, 2, 4, true, [0, 1, 2, 3]);
            check!(vld1q_u64_x4, vst1q_u64_x4, u64, 2, 4, false, [0, 1, 2, 3]);
            check!(vld2_f32, vst2_f32, f32, 2, 2, true, [0, 1]);
            check!(vld1_f32_x2, vst1_f32_x2, f32, 2, 2, false, [0, 1]);
            check!(vld3_f32, vst3_f32, f32, 2, 3, true, [0, 1, 2]);
            check!(vld1_f32_x3, vst1_f32_x3, f32, 2, 3, false, [0, 1, 2]);
            check!(vld4_f32, vst4_f32, f32, 2, 4, true, [0, 1, 2, 3]);
            check!(vld1_f32_x4, vst1_f32_x4, f32, 2, 4, false, [0, 1, 2, 3]);
            check!(vld2q_f32, vst2q_f32, f32, 4, 2, true, [0, 1]);
            check!(vld1q_f32_x2, vst1q_f32_x2, f32, 4, 2, false, [0, 1]);
            check!(vld3q_f32, vst3q_f32, f32, 4, 3, true, [0, 1, 2]);
            check!(vld1q_f32_x3, vst1q_f32_x3, f32, 4, 3, false, [0, 1, 2]);
            check!(vld4q_f32, vst4q_f32, f32, 4, 4, true, [0, 1, 2, 3]);
            check!(vld1q_f32_x4, vst1q_f32_x4, f32, 4, 4, false, [0, 1, 2, 3]);
            check!(vld2_f64, vst2_f64, f64, 1, 2, true, [0, 1]);
            check!(vld1_f64_x2, vst1_f64_x2, f64, 1, 2, false, [0, 1]);
            check!(vld3_f64, vst3_f64, f64, 1, 3, true, [0, 1, 2]);
            check!(vld1_f64_x3, vst1_f64_x3, f64, 1, 3, false, [0, 1, 2]);
            check!(vld4_f64, vst4_f64, f64, 1, 4, true, [0, 1, 2, 3]);
            check!(vld1_f64_x4, vst1_f64_x4, f64, 1, 4, false, [0, 1, 2, 3]);
            check!(vld2q_f64, vst2q_f64, f64, 2, 2, true, [0, 1]);
            check!(vld1q_f64_x2, vst1q_f64_x2, f64, 2, 2, false, [0, 1]);
            check!(vld3q_f64, vst3q_f64, f64, 2, 3, true, [0, 1, 2]);
            check!(vld1q_f64_x3, vst1q_f64_x3, f64, 2, 3, false, [0, 1, 2]);
            check!(vld4q_f64, vst4q_f64, f64, 2, 4, true, [0, 1, 2, 3]);
            check!(vld1q_f64_x4, vst1q_f64_x4, f64, 2, 4, false, [0, 1, 2, 3]);
        }
    }
}

fn main() {
    #[cfg(target_arch = "aarch64")]
    neon::run();
}
