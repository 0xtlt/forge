//! Differential test for AArch64 NEON dotprod intrinsics and inline
//! `smmla`/`ummla`/`usmmla` helpers without `#[target_feature]` on the helper.

use core::arch::aarch64::*;
use core::arch::asm;
use std::arch::is_aarch64_feature_detected as has;

fn s8x16(arr: [i8; 16]) -> int8x16_t {
    unsafe { vld1q_s8(arr.as_ptr()) }
}
fn s8x8(arr: [i8; 8]) -> int8x8_t {
    unsafe { vld1_s8(arr.as_ptr()) }
}
fn u8x16(arr: [u8; 16]) -> uint8x16_t {
    unsafe { vld1q_u8(arr.as_ptr()) }
}
fn u8x8(arr: [u8; 8]) -> uint8x8_t {
    unsafe { vld1_u8(arr.as_ptr()) }
}
fn s32x4(arr: [i32; 4]) -> int32x4_t {
    unsafe { vld1q_s32(arr.as_ptr()) }
}
fn s32x2(arr: [i32; 2]) -> int32x2_t {
    unsafe { vld1_s32(arr.as_ptr()) }
}
fn u32x4(arr: [u32; 4]) -> uint32x4_t {
    unsafe { vld1q_u32(arr.as_ptr()) }
}
fn u32x2(arr: [u32; 2]) -> uint32x2_t {
    unsafe { vld1_u32(arr.as_ptr()) }
}

fn to_s32x4(v: int32x4_t) -> [i32; 4] {
    let mut out = [0i32; 4];
    unsafe { vst1q_s32(out.as_mut_ptr(), v) };
    out
}
fn to_s32x2(v: int32x2_t) -> [i32; 2] {
    let mut out = [0i32; 2];
    unsafe { vst1_s32(out.as_mut_ptr(), v) };
    out
}
fn to_u32x4(v: uint32x4_t) -> [u32; 4] {
    let mut out = [0u32; 4];
    unsafe { vst1q_u32(out.as_mut_ptr(), v) };
    out
}
fn to_u32x2(v: uint32x2_t) -> [u32; 2] {
    let mut out = [0u32; 2];
    unsafe { vst1_u32(out.as_mut_ptr(), v) };
    out
}

/// Intentionally omits `#[target_feature(enable = "i8mm")]`, relying on callers.
#[inline(always)]
unsafe fn smmla_helper(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe {
        asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    acc
}

#[inline(always)]
unsafe fn ummla_helper(mut acc: uint32x4_t, a: uint8x16_t, b: uint8x16_t) -> uint32x4_t {
    unsafe {
        asm!(
            "ummla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

#[inline(always)]
unsafe fn usmmla_helper(mut acc: int32x4_t, a: uint8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe {
        asm!(
            "usmmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(nomem, nostack),
        );
    }
    acc
}

#[target_feature(enable = "dotprod")]
unsafe fn run_dotprod() {
    let sa = s8x16([i8::MIN, i8::MAX, -1, 1, -128, -128, -128, -128, 127, -127, 64, -64, 0, 13, -29, 42]);
    let sb = s8x16([i8::MIN, i8::MIN, i8::MAX, -1, -128, 127, -1, 1, -128, 127, -3, 5, 99, -7, 11, -19]);
    let sacc = s32x4([i32::MAX - 10, i32::MIN + 10, -1, 42]);
    let sr = vdotq_s32(sacc, sa, sb);
    // Keep sacc live across vdotq_s32 to exercise non-reusing allocation.
    let sr_live = vaddq_s32(sr, sacc);
    println!("vdotq_s32 {:?} live {:?}", to_s32x4(sr), to_s32x4(sr_live));

    let sa8 = s8x8([i8::MIN, i8::MAX, -1, 1, -128, -128, 127, -64]);
    let sb8 = s8x8([i8::MIN, -1, i8::MAX, 2, -128, 127, -127, 3]);
    let sacc2 = s32x2([i32::MAX - 5, i32::MIN + 5]);
    println!("vdot_s32 {:?}", to_s32x2(vdot_s32(sacc2, sa8, sb8)));

    let ua = u8x16([u8::MAX, u8::MAX, u8::MAX, u8::MAX, 0, 1, 2, 3, 250, 251, 252, 253, 128, 129, 130, 131]);
    let ub = u8x16([u8::MAX, u8::MAX, u8::MAX, u8::MAX, 255, 254, 253, 252, 10, 20, 30, 40, 2, 3, 4, 5]);
    let uacc = u32x4([u32::MAX - 100, 0, 123456, u32::MAX]);
    println!("vdotq_u32 {:?}", to_u32x4(vdotq_u32(uacc, ua, ub)));

    let ua8 = u8x8([u8::MAX, 254, 253, 252, 1, 2, 3, 4]);
    let ub8 = u8x8([u8::MAX, 100, 200, 50, 255, 255, 255, 255]);
    let uacc2 = u32x2([u32::MAX - 7, 99]);
    println!("vdot_u32 {:?}", to_u32x2(vdot_u32(uacc2, ua8, ub8)));

    // Indexed lane forms across every valid lane index.
    println!(
        "vdotq_laneq_s32 {:?} {:?} {:?} {:?}",
        to_s32x4(vdotq_laneq_s32::<0>(sacc, sa, sb)),
        to_s32x4(vdotq_laneq_s32::<1>(sacc, sa, sb)),
        to_s32x4(vdotq_laneq_s32::<2>(sacc, sa, sb)),
        to_s32x4(vdotq_laneq_s32::<3>(sacc, sa, sb)),
    );
    println!(
        "vdotq_lane_s32 {:?} {:?}",
        to_s32x4(vdotq_lane_s32::<0>(sacc, sa, sb8)),
        to_s32x4(vdotq_lane_s32::<1>(sacc, sa, sb8)),
    );
    println!(
        "vdot_laneq_s32 {:?} {:?} {:?} {:?}",
        to_s32x2(vdot_laneq_s32::<0>(sacc2, sa8, sb)),
        to_s32x2(vdot_laneq_s32::<1>(sacc2, sa8, sb)),
        to_s32x2(vdot_laneq_s32::<2>(sacc2, sa8, sb)),
        to_s32x2(vdot_laneq_s32::<3>(sacc2, sa8, sb)),
    );
    println!(
        "vdot_lane_s32 {:?} {:?}",
        to_s32x2(vdot_lane_s32::<0>(sacc2, sa8, sb8)),
        to_s32x2(vdot_lane_s32::<1>(sacc2, sa8, sb8)),
    );
    println!(
        "vdotq_laneq_u32 {:?} {:?} {:?} {:?}",
        to_u32x4(vdotq_laneq_u32::<0>(uacc, ua, ub)),
        to_u32x4(vdotq_laneq_u32::<1>(uacc, ua, ub)),
        to_u32x4(vdotq_laneq_u32::<2>(uacc, ua, ub)),
        to_u32x4(vdotq_laneq_u32::<3>(uacc, ua, ub)),
    );
    println!(
        "vdotq_lane_u32 {:?} {:?}",
        to_u32x4(vdotq_lane_u32::<0>(uacc, ua, ub8)),
        to_u32x4(vdotq_lane_u32::<1>(uacc, ua, ub8)),
    );
    println!(
        "vdot_laneq_u32 {:?} {:?} {:?} {:?}",
        to_u32x2(vdot_laneq_u32::<0>(uacc2, ua8, ub)),
        to_u32x2(vdot_laneq_u32::<1>(uacc2, ua8, ub)),
        to_u32x2(vdot_laneq_u32::<2>(uacc2, ua8, ub)),
        to_u32x2(vdot_laneq_u32::<3>(uacc2, ua8, ub)),
    );
    println!(
        "vdot_lane_u32 {:?} {:?}",
        to_u32x2(vdot_lane_u32::<0>(uacc2, ua8, ub8)),
        to_u32x2(vdot_lane_u32::<1>(uacc2, ua8, ub8)),
    );
}

#[target_feature(enable = "i8mm")]
unsafe fn run_i8mm() {
    let sa = s8x16([i8::MIN, i8::MAX, -1, 1, -128, 127, -64, 63, -128, -128, -128, -128, 127, 127, 127, 127]);
    let sb = s8x16([i8::MIN, -1, i8::MAX, 2, 127, -128, 3, -5, 1, -1, 2, -2, -128, 127, -128, 127]);
    let sacc = s32x4([i32::MAX - 20, i32::MIN + 20, -1000, 777]);

    let sm = unsafe { smmla_helper(sacc, sa, sb) };
    // Keep sacc live after smmla and test aliasing a == b.
    let sm_alias = unsafe { smmla_helper(sacc, sa, sa) };
    let sm_sum = vaddq_s32(vaddq_s32(sm, sm_alias), sacc);
    println!("smmla {:?} alias {:?} live {:?}", to_s32x4(sm), to_s32x4(sm_alias), to_s32x4(sm_sum));

    // Loop accumulation to exercise register reuse (rd == acc).
    let mut loop_acc = s32x4([1, -2, 3, -4]);
    for _ in 0..8 {
        loop_acc = unsafe { smmla_helper(loop_acc, sa, sb) };
    }
    println!("smmla_loop {:?}", to_s32x4(loop_acc));

    let ua = u8x16([u8::MAX, 254, 128, 1, 0, 255, 200, 100, 255, 255, 255, 255, 10, 20, 30, 40]);
    let ub = u8x16([u8::MAX, 1, 2, 3, 255, 254, 253, 252, 5, 6, 7, 8, 255, 0, 255, 128]);
    let uacc = u32x4([u32::MAX - 50, 0, 1234, u32::MAX]);
    let um = unsafe { ummla_helper(uacc, ua, ub) };
    let um_alias = unsafe { ummla_helper(uacc, ua, ua) };
    println!("ummla {:?} alias {:?}", to_u32x4(um), to_u32x4(um_alias));

    let usm = unsafe { usmmla_helper(sacc, ua, sb) };
    println!("usmmla {:?}", to_s32x4(usm));
}

fn main() {
    if has!("dotprod") {
        unsafe { run_dotprod() };
    } else {
        println!("dotprod: unavailable");
    }
    if has!("i8mm") {
        unsafe { run_i8mm() };
    } else {
        println!("i8mm: unavailable");
    }
}
