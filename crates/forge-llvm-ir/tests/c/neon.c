// NEON intrinsics, as in BLAKE3, zstd and SQLite.
#include <arm_neon.h>
#include "simd.h"

#define ALL_INTS(X) \
    X(s8, int8x8_t) X(u8, uint8x8_t) X(s16, int16x4_t) X(u16, uint16x4_t) X(s32, int32x2_t) X(u32, uint32x2_t)
#define ALL_INTS_Q(X) \
    X(s8, int8x16_t) X(u8, uint8x16_t) X(s16, int16x8_t) X(u16, uint16x8_t) X(s32, int32x4_t) X(u32, uint32x4_t)

#define TWO_OPERANDS(q, t, v) \
    static NOINLINE void two##q##_##t(v a, v b) { \
        DUMP(vmax##q##_##t(a, b)); DUMP(vmin##q##_##t(a, b)); DUMP(vpadd##q##_##t(a, b)); DUMP(vpmax##q##_##t(a, b)); DUMP(vpmin##q##_##t(a, b)); \
        DUMP(vabd##q##_##t(a, b)); DUMP(vhadd##q##_##t(a, b)); DUMP(vrhadd##q##_##t(a, b)); DUMP(vhsub##q##_##t(a, b)); \
        DUMP(vqadd##q##_##t(a, b)); DUMP(vqsub##q##_##t(a, b)); DUMP(vaba##q##_##t(a, b, a)); \
        DUMP(vpaddl##q##_##t(a)); DUMP(vtst##q##_##t(a, b)); DUMP(vceq##q##_##t(a, b)); DUMP(vcgt##q##_##t(a, b)); \
        DUMP(vsri##q##_n_##t(a, b, 3)); DUMP(vsli##q##_n_##t(a, b, 5)); DUMP(vshl##q##_n_##t(a, 2)); DUMP(vshr##q##_n_##t(a, 2)); \
        DUMP(vsra##q##_n_##t(a, b, 1)); DUMP(vrshr##q##_n_##t(a, 3)); DUMP(vqshl##q##_n_##t(a, 2)); \
        DUMP(vmul##q##_##t(a, b)); DUMP(vmla##q##_##t(a, b, b)); \
        DUMP(vaddv##q##_##t(a)); DUMP(vaddlv##q##_##t(a)); DUMP(vmaxv##q##_##t(a)); DUMP(vminv##q##_##t(b)); \
    }
#define TWO_D(t, v) TWO_OPERANDS(, t, v)
#define TWO_Q(t, v) TWO_OPERANDS(q, t, v)
ALL_INTS(TWO_D)
ALL_INTS_Q(TWO_Q)

static NOINLINE void shifts(const uint8_t *p) {
    uint8x16_t a = vld1q_u8(p), b = vld1q_u8(p + 16);
    int8x16_t by = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(b, vdupq_n_u8(15)), vdupq_n_u8(8)));
    DUMP(vshlq_u8(a, by)); DUMP(vshlq_s8(vreinterpretq_s8_u8(a), by)); DUMP(vrshlq_u8(a, by)); DUMP(vqshlq_u8(a, by));
    DUMP(vshlq_u32(vreinterpretq_u32_u8(a), vreinterpretq_s32_s8(vandq_s8(by, vreinterpretq_s8_u32(vdupq_n_u32(31))))));
    DUMP(vshlq_s64(vreinterpretq_s64_u8(a), vdupq_n_s64(-9)));
    uint16x8_t w = vreinterpretq_u16_u8(a);
    DUMP(vshrn_n_u16(w, 4)); DUMP(vrshrn_n_u16(w, 3)); DUMP(vqmovn_u16(w)); DUMP(vqmovun_s16(vreinterpretq_s16_u16(w)));
    DUMP(vqmovn_s16(vreinterpretq_s16_u16(w))); DUMP(vqshrn_n_u16(w, 2)); DUMP(vqrshrn_n_u16(w, 2)); DUMP(vshrn_high_n_u16(vget_low_u8(a), w, 4));
    DUMP(vmovn_u16(w)); DUMP(vmovl_u8(vget_low_u8(a))); DUMP(vmovl_high_s16(vreinterpretq_s16_u8(a))); DUMP(vshll_n_u8(vget_low_u8(b), 3));
    DUMP(vsriq_n_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b), 40)); DUMP(vsli_n_u64(vreinterpret_u64_u8(vget_low_u8(a)), vreinterpret_u64_u8(vget_low_u8(b)), 11));
    DUMP(vsrid_n_u64(0x1122334455667788, 0x99aabbccddeeff00, 12)); DUMP(vqaddq_s64(vreinterpretq_s64_u8(a), vreinterpretq_s64_u8(b)));
}

static NOINLINE void tables(const uint8_t *p) {
    uint8x16x4_t t = vld1q_u8_x4(p);
    uint8x16_t i = vandq_u8(vld1q_u8(p + 64), vdupq_n_u8(79));
    DUMP(vqtbl1q_u8(t.val[0], i)); DUMP((vqtbl2q_u8((uint8x16x2_t){ { t.val[0], t.val[1] } }, i)));
    DUMP((vqtbl3q_u8((uint8x16x3_t){ { t.val[0], t.val[1], t.val[2] } }, i))); DUMP(vqtbl4q_u8(t, i));
    DUMP(vqtbx1q_u8(t.val[3], t.val[0], i)); DUMP(vqtbx4q_u8(i, t, i)); DUMP(vqtbl1_u8(t.val[1], vget_low_u8(i)));
    DUMP(vtbl1_u8(vget_low_u8(t.val[2]), vget_low_u8(i))); DUMP((vtbl2_u8((uint8x8x2_t){ { vget_low_u8(t.val[2]), vget_high_u8(t.val[0]) } }, vget_low_u8(i))));
}

static NOINLINE void structures(const uint8_t *p) {
    static uint8_t to[256];
    uint8x16x2_t a = vld2q_u8(p);
    uint8x16x3_t b = vld3q_u8(p + 1);
    uint32x4x4_t c = vld4q_u32((const uint32_t *)(p + 4));
    uint16x4x4_t d = vld4_u16((const uint16_t *)(p + 2));
    uint64x1x2_t e = vld2_u64((const uint64_t *)(p + 8));
    uint16x8x2_t f = vld2q_dup_u16((const uint16_t *)(p + 6));
    DUMP(a); DUMP(b); DUMP(c); DUMP(d); DUMP(e); DUMP(f);
    a.val[0] = veorq_u8(a.val[0], b.val[2]);
    vst2q_u8(to, a); vst3q_u8(to + 32, b); vst4q_u32((uint32_t *)(to + 80), c); vst4_u16((uint16_t *)(to + 144), d);
    c = vld4q_lane_u32((const uint32_t *)p, c, 2); vst2q_lane_u16((uint16_t *)(to + 176), f, 5);
    DUMP(c);
    uint32x4x2_t g = { { c.val[0], c.val[3] } };
    vst1q_u32_x2((uint32_t *)(to + 192), g);
    dump("stored", to, sizeof to);
    DUMP(vld1_dup_u8(p + 9)); DUMP(vld1q_lane_u8(p + 10, a.val[0], 11));
}

// Half lanes, which travel in integer registers one at a time.
static NOINLINE void halves(const uint8_t *p) {
    static uint8_t to[48];
    const float16_t *h = (const float16_t *)p;
    float16x8x2_t a = vld2q_dup_f16(h);
    float16x8x3_t b = vld3q_dup_f16(h + 3);
    float16x8x4_t c = vld4q_dup_f16(h + 5);
    float16x4x2_t d = vld2_dup_f16(h + 2);
    float16x4x3_t e = vld3_dup_f16(h + 7);
    float16x4x4_t f = vld4_dup_f16(h + 1);
    DUMP(a); DUMP(b); DUMP(c); DUMP(d); DUMP(e); DUMP(f);
    a = vld2q_lane_f16(h + 9, a, 7); b = vld3q_lane_f16(h + 11, b, 0); c = vld4q_lane_f16(h + 13, c, 4);
    d = vld2_lane_f16(h + 8, d, 3); e = vld3_lane_f16(h + 6, e, 1); f = vld4_lane_f16(h + 4, f, 2);
    DUMP(a); DUMP(b); DUMP(c); DUMP(d); DUMP(e); DUMP(f);
    vst2q_lane_f16((float16_t *)to, a, 7); vst3q_lane_f16((float16_t *)(to + 6), b, 0); vst4q_lane_f16((float16_t *)(to + 14), c, 5);
    vst2_lane_f16((float16_t *)(to + 24), d, 3); vst3_lane_f16((float16_t *)(to + 30), e, 2); vst4_lane_f16((float16_t *)(to + 38), f, 1);
    dump("stored", to, sizeof to);
    DUMP(vld1q_dup_f16(h + 4)); DUMP(vld1q_lane_f16(h + 5, a.val[0], 6));
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    DUMP(vextq_f16(a.val[0], c.val[1], 3)); DUMP(vzip1q_f16(b.val[0], b.val[1]));
#endif
}

static NOINLINE void products(const uint8_t *p) {
    uint8x8_t a = vld1_u8(p), b = vld1_u8(p + 8);
    int16x4_t c = vld1_s16((const int16_t *)(p + 16)), d = vld1_s16((const int16_t *)(p + 24));
    int32x4_t e = vld1q_s32((const int32_t *)(p + 32)), f = vld1q_s32((const int32_t *)(p + 48));
    DUMP(vmull_u8(a, b)); DUMP(vmull_s16(c, d)); DUMP(vmlal_s16(e, c, d)); DUMP(vmull_p8(vreinterpret_p8_u8(a), vreinterpret_p8_u8(b)));
    DUMP(vabdl_u8(a, b)); DUMP(vabal_u8(vmovl_u8(a), a, b)); DUMP(vaddl_u8(a, b)); DUMP(vsubhn_s32(e, f)); DUMP(vaddhn_s32(e, f));
    DUMP(vqdmulhq_s32(e, f)); DUMP(vqrdmulh_s16(c, d)); DUMP(vqdmull_s16(c, d)); DUMP(vmull_high_s32(e, f)); DUMP(vpadalq_s16(e, vreinterpretq_s16_s32(f)));
    DUMP(vpadalq_u8(vmovl_u8(a), vcombine_u8(a, b)));
}

static NOINLINE void bits(const uint8_t *p) {
    uint8x16_t a = vld1q_u8(p), b = vld1q_u8(p + 16), c = vld1q_u8(p + 32);
    DUMP(vbslq_u8(a, b, c)); DUMP(vcntq_u8(a)); DUMP(vrbitq_u8(a)); DUMP(vclzq_u32(vreinterpretq_u32_u8(a))); DUMP(vclsq_s16(vreinterpretq_s16_u8(a)));
    DUMP(vrev32q_u8(a)); DUMP(vrev64q_u16(vreinterpretq_u16_u8(a))); DUMP(vextq_u8(a, b, 5)); DUMP(vzip1q_u8(a, b)); DUMP(vuzp2q_u16(vreinterpretq_u16_u8(a), vreinterpretq_u16_u8(b)));
    DUMP(vtrnq_u32(vreinterpretq_u32_u8(a), vreinterpretq_u32_u8(b))); DUMP(vabsq_s8(vreinterpretq_s8_u8(a))); DUMP(vqabsq_s8(vreinterpretq_s8_u8(a)));
    DUMP(vqnegq_s16(vreinterpretq_s16_u8(a))); DUMP(vbicq_u8(a, b)); DUMP(vornq_u8(a, b)); DUMP(vgetq_lane_u64(vreinterpretq_u64_u8(a), 1));
    uint8x8_t mask = vshrn_n_u16(vreinterpretq_u16_u8(vceqq_u8(a, vdupq_n_u8(p[3]))), 4);
    DUMP(__builtin_ctzll(vget_lane_u64(vreinterpret_u64_u8(mask), 0) | 1ull << 63));
}

static NOINLINE void floats(float32x4_t a, float32x4_t b, float64x2_t c, float64x2_t d, float32x2_t e) {
    DUMP(vmaxnmq_f32(a, b)); DUMP(vminnmq_f64(c, d)); DUMP(vpaddq_f32(a, b)); DUMP(vpadd_f32(e, e)); DUMP(vpmaxq_f32(a, b)); DUMP(vabdq_f32(a, b));
    DUMP(vfmaq_f32(a, b, a)); DUMP(vfmsq_f64(c, d, d)); DUMP(vfma_f32(e, e, vget_low_f32(b))); DUMP(vfmaq_n_f32(a, b, 3)); DUMP(vaddvq_f32(a)); DUMP(vaddvq_f64(c));
    DUMP(vmaxvq_f32(a)); DUMP(vminnmvq_f32(b)); DUMP(vcvtq_s32_f32(a)); DUMP(vcvtnq_s32_f32(a)); DUMP(vcvtmq_u32_f32(vabsq_f32(a))); DUMP(vcvtq_n_f32_s32(vcvtq_s32_f32(a), 4));
    DUMP(vrndnq_f32(a)); DUMP(vrndmq_f64(c)); DUMP(vsqrtq_f32(vabsq_f32(a))); DUMP(vcvt_f64_f32(e)); DUMP(vcvt_f32_f64(c)); DUMP(vmulxq_f32(a, b)); DUMP(vcageq_f32(a, b));
    DUMP(vrecpeq_f32(b)); DUMP(vrsqrteq_f32(vabsq_f32(b))); DUMP(vrecpsq_f32(a, b)); DUMP(vrsqrtsq_f64(c, d));
}

// The rotations and the transposition of BLAKE3, inlined.
static inline uint32x4_t rot16(uint32x4_t x) { return vreinterpretq_u32_u16(vrev32q_u16(vreinterpretq_u16_u32(x))); }
static inline uint32x4_t rot12(uint32x4_t x) { return vsriq_n_u32(vshlq_n_u32(x, 32 - 12), x, 12); }
static NOINLINE uint32x4_t rounds(uint32x4_t v[4], int n) {
    while (n--) {
        v[0] = vaddq_u32(v[0], v[1]); v[3] = rot16(veorq_u32(v[3], v[0]));
        v[2] = vaddq_u32(v[2], v[3]); v[1] = rot12(veorq_u32(v[1], v[2]));
        uint32x4x2_t t = vtrnq_u32(v[0], v[1]);
        v[0] = t.val[0]; v[1] = t.val[1];
    }
    return veorq_u32(v[1], v[2]);
}

int main(void) {
    for (int k = 0; k < 3; k++) {
        fill(k * 7919 + 1);
        for (int i = 0; i < 2; i++) {
            const uint8_t *p = data + 100 * i;
#define RUN_D(t, v) two_##t(vld1_##t((const void *)p), vld1_##t((const void *)(p + 32)));
#define RUN_Q(t, v) twoq_##t(vld1q_##t((const void *)p), vld1q_##t((const void *)(p + 32)));
            ALL_INTS(RUN_D)
            ALL_INTS_Q(RUN_Q)
            shifts(p); tables(p); structures(p); halves(p); products(p); bits(p);
        }
        float32x4_t a = vcvtq_n_f32_s32(vshrq_n_s32(vld1q_s32((const int32_t *)data), 8), 10), b = vcvtq_n_f32_s32(vld1q_s32((const int32_t *)(data + 16)), 25);
        floats(a, b, vcvt_f64_f32(vget_low_f32(a)), vcvt_high_f64_f32(b), vget_high_f32(a));
        uint32x4_t v[4];
        memcpy(v, data, sizeof v);
        DUMP(rounds(v, 20));
        dump("v", v, sizeof v);
    }
    return 0;
}
