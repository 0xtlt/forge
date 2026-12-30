//! End-to-end tests for scalar `f16` (IEEE-754 binary16):
//! loads/stores, constants, bitcasts, sign-bit ops, conversions,
//! arithmetic, comparisons (standalone, brif, select), integer casts,
//! stack-spilled ABI calls, register pressure across calls, and C `_Float16`
//! ABI interop.

mod common;

use forge::OptLevel;

const F16_IR: &str = r#"
decl @c_bump_f16(f16) -> f16 import

func @h_from_bits(i16) -> f16 export {
block0(x: i16):
  h = bitcast.f16 x
  return h
}

func @h_to_bits(f16) -> i16 export {
block0(x: f16):
  b = bitcast.i16 x
  return b
}

func @h_load_store(ptr, ptr) export {
block0(src: ptr, dst: ptr):
  v = load.f16 src
  store.f16 v, dst
  return
}

func @h_const_one() -> f16 export {
block0:
  k = fconst.f16 0x3c00
  return k
}

func @h_const_zero() -> f16 export {
block0:
  k = fconst.f16 0x0
  return k
}

func @h_neg(f16) -> f16 export {
block0(x: f16):
  r = fneg.f16 x
  return r
}

func @h_abs(f16) -> f16 export {
block0(x: f16):
  r = fabs.f16 x
  return r
}

func @h_copysign(f16, f16) -> f16 export {
block0(x: f16, y: f16):
  r = fcopysign x, y
  return r
}

func @h_to_f32(f16) -> f32 export {
block0(x: f16):
  r = fpromote.f32 x
  return r
}

func @h_from_f32(f32) -> f16 export {
block0(x: f32):
  r = fdemote.f16 x
  return r
}

func @h_to_f64(f16) -> f64 export {
block0(x: f16):
  r = fpromote.f64 x
  return r
}

func @h_from_f64(f64) -> f16 export {
block0(x: f64):
  r = fdemote.f16 x
  return r
}

func @h_add(f16, f16) -> f16 export {
block0(a: f16, b: f16):
  r = fadd a, b
  return r
}

func @h_sub(f16, f16) -> f16 export {
block0(a: f16, b: f16):
  r = fsub a, b
  return r
}

func @h_mul(f16, f16) -> f16 export {
block0(a: f16, b: f16):
  r = fmul a, b
  return r
}

func @h_div(f16, f16) -> f16 export {
block0(a: f16, b: f16):
  r = fdiv a, b
  return r
}

func @h_min(f16, f16) -> f16 export {
block0(a: f16, b: f16):
  r = fmin a, b
  return r
}

func @h_max(f16, f16) -> f16 export {
block0(a: f16, b: f16):
  r = fmax a, b
  return r
}

func @h_sqrt(f16) -> f16 export {
block0(x: f16):
  r = sqrt.f16 x
  return r
}

func @h_floor(f16) -> f16 export {
block0(x: f16):
  r = floor.f16 x
  return r
}

func @h_ceil(f16) -> f16 export {
block0(x: f16):
  r = ceil.f16 x
  return r
}

func @h_trunc(f16) -> f16 export {
block0(x: f16):
  r = ftrunc.f16 x
  return r
}

func @h_round(f16) -> f16 export {
block0(x: f16):
  r = round.f16 x
  return r
}

func @h_nearest(f16) -> f16 export {
block0(x: f16):
  r = nearest.f16 x
  return r
}

func @h_cmps(f16, f16) -> i32 export {
block0(a: f16, b: f16):
  c0 = fcmp eq a, b
  c1 = fcmp ne a, b
  c2 = fcmp lt a, b
  c3 = fcmp le a, b
  c4 = fcmp gt a, b
  c5 = fcmp ge a, b
  c6 = fcmp ord a, b
  c7 = fcmp uno a, b
  b0 = uext.i32 c0
  b1 = uext.i32 c1
  s1 = iconst.i32 1
  b1s = ishl b1, s1
  m1 = bor b0, b1s
  b2 = uext.i32 c2
  s2 = iconst.i32 2
  b2s = ishl b2, s2
  m2 = bor m1, b2s
  b3 = uext.i32 c3
  s3 = iconst.i32 3
  b3s = ishl b3, s3
  m3 = bor m2, b3s
  b4 = uext.i32 c4
  s4 = iconst.i32 4
  b4s = ishl b4, s4
  m4 = bor m3, b4s
  b5 = uext.i32 c5
  s5 = iconst.i32 5
  b5s = ishl b5, s5
  m5 = bor m4, b5s
  b6 = uext.i32 c6
  s6 = iconst.i32 6
  b6s = ishl b6, s6
  m6 = bor m5, b6s
  b7 = uext.i32 c7
  s7 = iconst.i32 7
  b7s = ishl b7, s7
  m7 = bor m6, b7s
  return m7
}

func @h_select_brif(f16, f16, f16, f16) -> f16 export {
block0(a: f16, b: f16, x: f16, y: f16):
  lt = fcmp lt a, b
  sel = select lt, x, y
  gt = fcmp gt a, b
  brif gt, block1, block2
block1:
  r1 = fadd sel, a
  return r1
block2:
  return sel
}

func @h_to_i8(f16) -> i8 export {
block0(x: f16):
  r = ftos_sat.i8 x
  return r
}

func @h_to_u8(f16) -> i8 export {
block0(x: f16):
  r = ftou_sat.i8 x
  return r
}

func @h_to_i32(f16) -> i32 export {
block0(x: f16):
  r = ftos_sat.i32 x
  return r
}

func @h_to_u32(f16) -> i32 export {
block0(x: f16):
  r = ftou_sat.i32 x
  return r
}

func @h_to_i64(f16) -> i64 export {
block0(x: f16):
  r = ftos_sat.i64 x
  return r
}

func @h_to_u64(f16) -> i64 export {
block0(x: f16):
  r = ftou_sat.i64 x
  return r
}

func @h_from_i16(i16) -> f16 export {
block0(x: i16):
  r = stof.f16 x
  return r
}

func @h_from_u16(i16) -> f16 export {
block0(x: i16):
  r = utof.f16 x
  return r
}

func @h_from_i32(i32) -> f16 export {
block0(x: i32):
  r = stof.f16 x
  return r
}

func @h_from_u32(i32) -> f16 export {
block0(x: i32):
  r = utof.f16 x
  return r
}

func @h_from_i64(i64) -> f16 export {
block0(x: i64):
  r = stof.f16 x
  return r
}

func @h_from_u64(i64) -> f16 export {
block0(x: i64):
  r = utof.f16 x
  return r
}

func @h_many_args(f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16, f16) -> f16 export {
block0(a0: f16, a1: f16, a2: f16, a3: f16, a4: f16, a5: f16, a6: f16, a7: f16, a8: f16, a9: f16, a10: f16, a11: f16):
  s0 = fadd a0, a1
  s1 = fadd s0, a2
  s2 = fadd s1, a3
  s3 = fadd s2, a4
  s4 = fadd s3, a5
  s5 = fadd s4, a6
  s6 = fadd s5, a7
  s7 = fadd s6, a8
  s8 = fadd s7, a9
  s9 = fadd s8, a10
  s10 = fadd s9, a11
  return s10
}

func @h_spill_across_call(f16, f16, f16, f16, f16, f16, f16, f16) -> f16 export {
block0(a0: f16, a1: f16, a2: f16, a3: f16, a4: f16, a5: f16, a6: f16, a7: f16):
  b0 = fadd a0, a1
  b1 = fadd a2, a3
  b2 = fadd a4, a5
  b3 = fadd a6, a7
  k = call @c_bump_f16(b0)
  s0 = fadd k, a0
  s1 = fadd s0, a1
  s2 = fadd s1, a2
  s3 = fadd s2, a3
  s4 = fadd s3, a4
  s5 = fadd s4, a5
  s6 = fadd s5, a6
  s7 = fadd s6, a7
  s8 = fadd s7, b1
  s9 = fadd s8, b2
  s10 = fadd s9, b3
  return s10
}

func @h_sum_loop(ptr, i64) -> f16 export {
block0(p: ptr, n: i64):
  z = fconst.f16 0x0
  i0 = iconst.i64 0
  jump block1(i0, z)
block1(i: i64, acc: f16):
  done = icmp sge i, n
  brif done, block3, block2
block2:
  two = iconst.i64 2
  off = imul i, two
  addr = iadd p, off
  v = load.f16 addr
  acc1 = fadd acc, v
  one = iconst.i64 1
  i1 = iadd i, one
  jump block1(i1, acc1)
block3:
  return acc
}
"#;

const C_DRIVER: &str = r#"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern _Float16 h_from_bits(uint16_t x);
extern uint16_t h_to_bits(_Float16 x);
extern void h_load_store(const _Float16 *src, _Float16 *dst);
extern _Float16 h_const_one(void);
extern _Float16 h_const_zero(void);
extern _Float16 h_neg(_Float16 x);
extern _Float16 h_abs(_Float16 x);
extern _Float16 h_copysign(_Float16 x, _Float16 y);
extern float h_to_f32(_Float16 x);
extern _Float16 h_from_f32(float x);
extern double h_to_f64(_Float16 x);
extern _Float16 h_from_f64(double x);
extern _Float16 h_add(_Float16 a, _Float16 b);
extern _Float16 h_sub(_Float16 a, _Float16 b);
extern _Float16 h_mul(_Float16 a, _Float16 b);
extern _Float16 h_div(_Float16 a, _Float16 b);
extern _Float16 h_min(_Float16 a, _Float16 b);
extern _Float16 h_max(_Float16 a, _Float16 b);
extern _Float16 h_sqrt(_Float16 x);
extern _Float16 h_floor(_Float16 x);
extern _Float16 h_ceil(_Float16 x);
extern _Float16 h_trunc(_Float16 x);
extern _Float16 h_round(_Float16 x);
extern _Float16 h_nearest(_Float16 x);
extern int32_t h_cmps(_Float16 a, _Float16 b);
extern _Float16 h_select_brif(_Float16 a, _Float16 b, _Float16 x, _Float16 y);
extern int8_t h_to_i8(_Float16 x);
extern uint8_t h_to_u8(_Float16 x);
extern int32_t h_to_i32(_Float16 x);
extern uint32_t h_to_u32(_Float16 x);
extern int64_t h_to_i64(_Float16 x);
extern uint64_t h_to_u64(_Float16 x);
extern _Float16 h_from_i16(int16_t x);
extern _Float16 h_from_u16(uint16_t x);
extern _Float16 h_from_i32(int32_t x);
extern _Float16 h_from_u32(uint32_t x);
extern _Float16 h_from_i64(int64_t x);
extern _Float16 h_from_u64(uint64_t x);
extern _Float16 h_many_args(
    _Float16 a0, _Float16 a1, _Float16 a2, _Float16 a3,
    _Float16 a4, _Float16 a5, _Float16 a6, _Float16 a7,
    _Float16 a8, _Float16 a9, _Float16 a10, _Float16 a11);
extern _Float16 h_spill_across_call(
    _Float16 a0, _Float16 a1, _Float16 a2, _Float16 a3,
    _Float16 a4, _Float16 a5, _Float16 a6, _Float16 a7);
extern _Float16 h_sum_loop(const _Float16 *p, int64_t n);

_Float16 c_bump_f16(_Float16 x) {
    return x + (_Float16)0.5f;
}

static uint16_t f16_bits(_Float16 v) {
    uint16_t b;
    memcpy(&b, &v, 2);
    return b;
}

static _Float16 bits_f16(uint16_t b) {
    _Float16 v;
    memcpy(&v, &b, 2);
    return v;
}

static uint32_t f32_bits(float v) {
    uint32_t b;
    memcpy(&b, &v, 4);
    return b;
}

static float bits_f32(uint32_t b) {
    float v;
    memcpy(&v, &b, 4);
    return v;
}

static double bits_f64(uint64_t b) {
    double v;
    memcpy(&v, &b, 8);
    return v;
}

static int is_nan16(uint16_t b) { return (b & 0x7fff) > 0x7c00; }

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: " msg "\n", ##__VA_ARGS__); \
        exit(1); \
    } \
} while (0)

int main(void) {
    // 1. Constants
    CHECK(f16_bits(h_const_one()) == 0x3c00, "const_one=%04x", f16_bits(h_const_one()));
    CHECK(f16_bits(h_const_zero()) == 0x0000, "const_zero=%04x", f16_bits(h_const_zero()));

    // 2. Exhaustive all 65,536 binary16 bit patterns:
    //    bitcast, load/store (with guard bytes), fneg, fabs, fcopysign, f16<->f32, f16<->f64
    for (uint32_t raw = 0; raw <= 0xffff; raw++) {
        uint16_t b = (uint16_t)raw;
        _Float16 h = h_from_bits(b);
        CHECK(f16_bits(h) == b, "from_bits %04x -> %04x", b, f16_bits(h));
        CHECK(h_to_bits(h) == b, "to_bits %04x -> %04x", b, h_to_bits(h));
        CHECK(f16_bits(h_neg(h)) == (uint16_t)(b ^ 0x8000), "neg %04x", b);
        CHECK(f16_bits(h_abs(h)) == (uint16_t)(b & 0x7fff), "abs %04x", b);
        CHECK(f16_bits(h_copysign(h, bits_f16(0xbc00))) == (uint16_t)(b | 0x8000), "copysign- %04x", b);
        CHECK(f16_bits(h_copysign(h, bits_f16(0x3c00))) == (uint16_t)(b & 0x7fff), "copysign+ %04x", b);

        // Guarded 2-byte load/store (adjacent bytes must never be overwritten)
        uint8_t buf[6] = {0xa5, 0xa5, 0, 0, 0xa5, 0xa5};
        _Float16 src = bits_f16(b);
        h_load_store(&src, (_Float16 *)(buf + 2));
        uint16_t stored = (uint16_t)buf[2] | ((uint16_t)buf[3] << 8);
        CHECK(buf[0] == 0xa5 && buf[1] == 0xa5 && buf[4] == 0xa5 && buf[5] == 0xa5 && stored == b,
              "load_store %04x", b);

        float f = h_to_f32(h);
        float ref_f = (float)h;
        double d = h_to_f64(h);
        if (!is_nan16(b)) {
            CHECK(f32_bits(f) == f32_bits(ref_f), "h2s %04x: got %08x want %08x", b, f32_bits(f), f32_bits(ref_f));
            CHECK(f16_bits(h_from_f32(f)) == b, "roundtrip f32 %04x -> %04x", b, f16_bits(h_from_f32(f)));
            CHECK(f16_bits(h_from_f64(d)) == b, "roundtrip f64 %04x -> %04x", b, f16_bits(h_from_f64(d)));
        } else {
            CHECK(isnan(f) && isnan(d), "nan promote %04x", b);
            CHECK(is_nan16(f16_bits(h_from_f32(f))), "nan s2h %04x", b);
            CHECK(is_nan16(f16_bits(h_from_f64(d))), "nan d2h %04x", b);
        }
    }

    // 3. Exact f32 -> f16 rounding boundaries (ties-to-even, subnormal-to-normal, overflow)
    struct { uint32_t in; uint16_t want; } s2h_cases[] = {
        {0x00000000u, 0x0000}, {0x80000000u, 0x8000},
        {0x32ffffffu, 0x0000}, {0x33000000u, 0x0000}, {0x33000001u, 0x0001},
        {0x33800000u, 0x0001}, {0xb3000001u, 0x8001},
        {0x387fdfffu, 0x03ff}, {0x387fe000u, 0x0400}, {0x38800000u, 0x0400},
        {0x3f800fffu, 0x3c00}, {0x3f801000u, 0x3c00}, {0x3f801001u, 0x3c01},
        {0x3f802fffu, 0x3c01}, {0x3f803000u, 0x3c02}, {0x3f803001u, 0x3c02},
        {0x477fefffu, 0x7bff}, {0x477ff000u, 0x7c00}, {0x477ff001u, 0x7c00},
        {0xc77fefffu, 0xfbff}, {0xc77ff000u, 0xfc00},
        {0x47800000u, 0x7c00}, {0x7f7fffffu, 0x7c00}, {0x7f800000u, 0x7c00}, {0xff800000u, 0xfc00},
        {0x7f800001u, 0x7e00}, {0x7f802000u, 0x7e01}, {0x7fc00000u, 0x7e00}, {0x7fffffffu, 0x7fff},
    };
    for (size_t i = 0; i < sizeof(s2h_cases) / sizeof(s2h_cases[0]); i++) {
        uint16_t got = f16_bits(h_from_f32(bits_f32(s2h_cases[i].in)));
        CHECK(got == s2h_cases[i].want, "s2h[%zu] %08x: got %04x want %04x", i, s2h_cases[i].in, got, s2h_cases[i].want);
    }

    // 4. Exact f64 -> f16 single-rounding boundaries (no double rounding!)
    struct { uint64_t in; uint16_t want; } d2h_cases[] = {
        {0x0000000000000000ull, 0x0000}, {0x8000000000000000ull, 0x8000},
        {0x3e5fffffffffffffull, 0x0000}, {0x3e60000000000000ull, 0x0000}, {0x3e60000000000001ull, 0x0001},
        {0x3e70000000000000ull, 0x0001}, {0xbe60000000000001ull, 0x8001},
        {0x3f0ffbffffffffffull, 0x03ff}, {0x3f0ffc0000000000ull, 0x0400}, {0x3f10000000000000ull, 0x0400},
        // Double-rounding traps around 1.0 + 2^-11 and 1.0 + 3*2^-11:
        {0x3ff001ffffffffffull, 0x3c00}, {0x3ff0020000000000ull, 0x3c00}, {0x3ff0020000000001ull, 0x3c01},
        {0x3ff005ffffffffffull, 0x3c01}, {0x3ff0060000000000ull, 0x3c02}, {0x3ff0060000000001ull, 0x3c02},
        // Overflow boundary 65520:
        {0x40effdffffffffffull, 0x7bff}, {0x40effe0000000000ull, 0x7c00}, {0x40effe0000000001ull, 0x7c00},
        {0xc0effdffffffffffull, 0xfbff}, {0xc0effe0000000000ull, 0xfc00},
        {0x40f0000000000000ull, 0x7c00}, {0x7ff0000000000000ull, 0x7c00}, {0xfff0000000000000ull, 0xfc00},
        {0x7ff0000000000001ull, 0x7e00}, {0x7ff8040000000000ull, 0x7e01},
    };
    for (size_t i = 0; i < sizeof(d2h_cases) / sizeof(d2h_cases[0]); i++) {
        uint16_t got = f16_bits(h_from_f64(bits_f64(d2h_cases[i].in)));
        CHECK(got == d2h_cases[i].want, "d2h[%zu] %016llx: got %04x want %04x",
              i, (unsigned long long)d2h_cases[i].in, got, d2h_cases[i].want);
    }

    // 5. Arithmetic, rounding, min/max, and all 8 comparisons + select/brif
    uint16_t vals[] = {0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3555, 0x3c00, 0xbc00, 0x4400, 0x7bff, 0x7c00, 0xfc00, 0x7e00, 0x7c01};
    size_t nv = sizeof(vals) / sizeof(vals[0]);
    for (size_t i = 0; i < nv; i++) {
        _Float16 a = bits_f16(vals[i]);
        float af = (float)a;
        CHECK(is_nan16(vals[i]) || vals[i] >= 0x8000 || f16_bits(h_sqrt(a)) == f16_bits((_Float16)sqrtf(af)), "sqrt %04x", vals[i]);
        if (!is_nan16(vals[i])) {
            CHECK(f16_bits(h_floor(a)) == f16_bits((_Float16)floorf(af)), "floor %04x", vals[i]);
            CHECK(f16_bits(h_ceil(a)) == f16_bits((_Float16)ceilf(af)), "ceil %04x", vals[i]);
            CHECK(f16_bits(h_trunc(a)) == f16_bits((_Float16)truncf(af)), "trunc %04x", vals[i]);
            CHECK(f16_bits(h_round(a)) == f16_bits((_Float16)roundf(af)), "round %04x", vals[i]);
            CHECK(f16_bits(h_nearest(a)) == f16_bits((_Float16)nearbyintf(af)), "nearest %04x", vals[i]);
        }
        for (size_t j = 0; j < nv; j++) {
            _Float16 b = bits_f16(vals[j]);
            float bf = (float)b;
            _Float16 add = h_add(a, b), sub = h_sub(a, b), mul = h_mul(a, b), dv = h_div(a, b);
            _Float16 ref_add = (_Float16)(af + bf);
            _Float16 ref_sub = (_Float16)(af - bf);
            _Float16 ref_mul = (_Float16)(af * bf);
            _Float16 ref_div = (_Float16)(af / bf);
            CHECK(is_nan16(f16_bits(ref_add)) ? is_nan16(f16_bits(add)) : f16_bits(add) == f16_bits(ref_add), "add %04x %04x", vals[i], vals[j]);
            CHECK(is_nan16(f16_bits(ref_sub)) ? is_nan16(f16_bits(sub)) : f16_bits(sub) == f16_bits(ref_sub), "sub %04x %04x", vals[i], vals[j]);
            CHECK(is_nan16(f16_bits(ref_mul)) ? is_nan16(f16_bits(mul)) : f16_bits(mul) == f16_bits(ref_mul), "mul %04x %04x", vals[i], vals[j]);
            CHECK(is_nan16(f16_bits(ref_div)) ? is_nan16(f16_bits(dv)) : f16_bits(dv) == f16_bits(ref_div), "div %04x %04x", vals[i], vals[j]);

            int32_t mask = h_cmps(a, b);
            int uno = isnan(af) || isnan(bf);
            int32_t want = ((af == bf) << 0) | ((af != bf) << 1) | ((af < bf) << 2) | ((af <= bf) << 3)
                         | ((af > bf) << 4) | ((af >= bf) << 5) | ((!uno) << 6) | ((uno) << 7);
            CHECK(mask == want, "cmp %04x %04x: got %x want %x", vals[i], vals[j], mask, want);

            _Float16 sb = h_select_brif(a, b, bits_f16(0x3c00), bits_f16(0x4000));
            _Float16 want_sb = (af < bf) ? bits_f16(0x3c00) : bits_f16(0x4000);
            if (af > bf) want_sb = (_Float16)((float)want_sb + af);
            CHECK(is_nan16(f16_bits(want_sb)) ? is_nan16(f16_bits(sb)) : f16_bits(sb) == f16_bits(want_sb),
                  "select_brif %04x %04x", vals[i], vals[j]);
        }
    }
    // Signed-zero and NaN min/max
    CHECK(f16_bits(h_min(bits_f16(0x0000), bits_f16(0x8000))) == 0x8000, "min(+0,-0)");
    CHECK(f16_bits(h_max(bits_f16(0x0000), bits_f16(0x8000))) == 0x0000, "max(+0,-0)");
    CHECK(f16_bits(h_min(bits_f16(0x7e00), bits_f16(0x3c00))) == 0x3c00, "min(NaN,1)");
    CHECK(f16_bits(h_max(bits_f16(0x3c00), bits_f16(0x7e00))) == 0x3c00, "max(1,NaN)");

    // 6. Saturating float -> int and int -> float
    CHECK(h_to_i8(bits_f16(0x7bff)) == 127 && h_to_i8(bits_f16(0xfc00)) == -128 && h_to_i8(bits_f16(0x7e00)) == 0, "to_i8");
    CHECK(h_to_u8(bits_f16(0x7bff)) == 255 && h_to_u8(bits_f16(0xbc00)) == 0 && h_to_u8(bits_f16(0x7e00)) == 0, "to_u8");
    CHECK(h_to_i32(bits_f16(0x7bff)) == 65504 && h_to_i32(bits_f16(0x7c00)) == INT32_MAX && h_to_i32(bits_f16(0xfc00)) == INT32_MIN && h_to_i32(bits_f16(0x7e00)) == 0, "to_i32");
    CHECK(h_to_u32(bits_f16(0x7bff)) == 65504u && h_to_u32(bits_f16(0x7c00)) == UINT32_MAX && h_to_u32(bits_f16(0xbc00)) == 0u, "to_u32");
    CHECK(h_to_i64(bits_f16(0x7bff)) == 65504 && h_to_i64(bits_f16(0x7c00)) == INT64_MAX && h_to_i64(bits_f16(0xfc00)) == INT64_MIN, "to_i64");
    CHECK(h_to_u64(bits_f16(0x7bff)) == 65504ull && h_to_u64(bits_f16(0x7c00)) == UINT64_MAX && h_to_u64(bits_f16(0xbc00)) == 0ull, "to_u64");

    CHECK(f16_bits(h_from_i16(-123)) == f16_bits((_Float16)-123), "from_i16");
    CHECK(f16_bits(h_from_u16(65504)) == 0x7bff && f16_bits(h_from_u16(65520)) == 0x7c00, "from_u16");
    CHECK(f16_bits(h_from_i32(2049)) == 0x6800 && f16_bits(h_from_i32(2050)) == 0x6801 && f16_bits(h_from_i32(-65520)) == 0xfc00, "from_i32");
    CHECK(f16_bits(h_from_u32(65519)) == 0x7bff && f16_bits(h_from_u32(65520)) == 0x7c00, "from_u32");
    CHECK(f16_bits(h_from_i64(INT64_MAX)) == 0x7c00 && f16_bits(h_from_i64(INT64_MIN)) == 0xfc00, "from_i64");
    CHECK(f16_bits(h_from_u64(UINT64_MAX)) == 0x7c00 && f16_bits(h_from_u64(65504)) == 0x7bff, "from_u64");

    // 7. 12-argument stack-spilled ABI call, register pressure across call, and loop phi
    _Float16 many = h_many_args(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
    CHECK((float)many == 78.0f, "many_args=%f", (float)many);

    _Float16 sp = h_spill_across_call(1, 2, 3, 4, 5, 6, 7, 8);
    // b0=3 -> c_bump=3.5; + sum(1..8=36) + (b1=7) + (b2=11) + (b3=15) = 72.5
    CHECK((float)sp == 72.5f, "spill=%f", (float)sp);

    _Float16 arr[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    _Float16 loop = h_sum_loop(arr, 8);
    CHECK((float)loop == 36.0f, "sum_loop=%f", (float)loop);

    puts("ok");
    return 0;
}
"#;

#[test]
fn win64_f16_probe_distinguishes_register_classes() {
    use common::win64::integer_f16_move;
    assert_eq!(integer_f16_move("second:\n\tmovaps %xmm1, %xmm0\n\tret"), Some(false));
    assert_eq!(integer_f16_move("vmovaps xmm0, xmm1"), Some(false));
    assert_eq!(integer_f16_move("movw %dx, %ax"), Some(true));
    assert_eq!(integer_f16_move("movl %edx, %eax"), Some(true));
    assert_eq!(integer_f16_move("movzx eax, dx"), Some(true));
    assert_eq!(integer_f16_move("movq %rdx, %xmm0"), None);
}

#[test]
fn scalar_f16_end_to_end() {
    require_cc!();
    for opt in [OptLevel::O0, OptLevel::O2] {
        let out = common::run_opt("scalar_f16", &common::win64::c_fixture(F16_IR), C_DRIVER, opt);
        assert_eq!(out.trim(), "ok", "{opt:?}");
    }
}

/// On macOS, always exercise the x86-64 backend end-to-end under Rosetta 2
/// even when the host is Apple Silicon.
#[cfg(target_os = "macos")]
#[test]
fn scalar_f16_x86_64_rosetta() {
    if common::test_triple().starts_with("x86_64") {
        return; // already covered by scalar_f16_end_to_end
    }
    require_cc!();
    for opt in [OptLevel::O0, OptLevel::O2] {
        let opts = forge::CompileOptions {
            triple: "x86_64-apple-darwin".to_string(),
            opt_level: opt,
            verify: true,
            threads: 1,
            ..Default::default()
        };
        let obj = common::compile_ir_with(F16_IR, &opts);
        let dir = common::tmpdir();
        let tag = format!("f16-rosetta-{}-{opt:?}", std::process::id());
        let obj_path = dir.join(format!("{tag}.o"));
        let c_path = dir.join(format!("{tag}.c"));
        let exe_path = dir.join(format!("{tag}.exe"));
        std::fs::write(&obj_path, &obj).unwrap();
        std::fs::write(&c_path, C_DRIVER).unwrap();
        let link = std::process::Command::new("cc")
            .args(["-arch", "x86_64", "-O2", "-w", "-o"])
            .arg(&exe_path)
            .arg(&c_path)
            .arg(&obj_path)
            .output()
            .expect("linking x86_64 test");
        assert!(link.status.success(), "link failed:\n{}", String::from_utf8_lossy(&link.stderr));
        let run = std::process::Command::new(&exe_path).output().expect("running x86_64 binary under Rosetta");
        let _ = std::fs::remove_file(&obj_path);
        let _ = std::fs::remove_file(&c_path);
        let _ = std::fs::remove_file(&exe_path);
        assert!(
            run.status.success(),
            "Rosetta execution failed ({opt:?}):\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "ok", "{opt:?}");
    }
}

#[test]
fn scalar_f16_x86_64_object_emission() {
    for (triple, magic) in [
        ("x86_64-unknown-linux-gnu", &b"\x7fELF"[..]),
        ("x86_64-apple-darwin", &[0xcf, 0xfa, 0xed, 0xfe][..]),
    ] {
        for opt in [OptLevel::O0, OptLevel::O2] {
            let opts = forge::CompileOptions {
                triple: triple.to_string(),
                opt_level: opt,
                verify: true,
                threads: 1,
                ..Default::default()
            };
            let obj = common::compile_ir_with(F16_IR, &opts);
            assert_eq!(&obj[..magic.len()], magic, "{triple} {opt:?}");
        }
    }
}
