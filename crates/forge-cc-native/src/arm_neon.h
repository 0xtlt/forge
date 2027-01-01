#pragma once
#include <stdint.h>

/* AArch64 Advanced SIMD. Byte copies allow unaligned addresses and never
   access more than one vector, even for an eight-byte destination. */
typedef float float32_t;
typedef double float64_t;
#define __FC_INLINE static __inline__ __attribute__((__always_inline__, __unused__))
#define __FC_REP1(x) x
#define __FC_REP2(x) x, x
#define __FC_REP4(x) __FC_REP2(x), __FC_REP2(x)
#define __FC_REP8(x) __FC_REP4(x), __FC_REP4(x)
#define __FC_REP16(x) __FC_REP8(x), __FC_REP8(x)
#define __FC_TYPE(T, V, B, N, Q, S) \
  typedef T##_t V##_t __attribute__((__vector_size__(B))); \
  typedef struct { V##_t val[2]; } V##x2_t; \
  typedef struct { V##_t val[3]; } V##x3_t; \
  typedef struct { V##_t val[4]; } V##x4_t; \
  __FC_INLINE V##_t vld1##Q##_##S(const T##_t *p) { \
    V##_t x; __builtin_memcpy(&x, p, B); return x; \
  } \
  __FC_INLINE void vst1##Q##_##S(T##_t *p, V##_t x) { __builtin_memcpy(p, &x, B); } \
  __FC_INLINE V##_t vdup##Q##_n_##S(T##_t x) { return (V##_t){__FC_REP##N(x)}; } \
  __FC_INLINE V##_t vadd##Q##_##S(V##_t a, V##_t b) { return a + b; } \
  __FC_INLINE V##_t vsub##Q##_##S(V##_t a, V##_t b) { return a - b; }

#define __FC_INT(T, V, U, B, N, Q, S) \
  __FC_TYPE(T, V, B, N, Q, S) \
  __FC_INLINE V##_t vand##Q##_##S(V##_t a, V##_t b) { return a & b; } \
  __FC_INLINE V##_t vorr##Q##_##S(V##_t a, V##_t b) { return a | b; } \
  __FC_INLINE V##_t veor##Q##_##S(V##_t a, V##_t b) { return a ^ b; } \
  __FC_INLINE V##_t vbic##Q##_##S(V##_t a, V##_t b) { return a & ~b; } \
  __FC_INLINE V##_t vbsl##Q##_##S(U##_t m, V##_t a, V##_t b) { \
    return ((V##_t)m & a) | (~(V##_t)m & b); \
  } \
  __FC_INLINE U##_t vceq##Q##_##S(V##_t a, V##_t b) { return (U##_t)(a == b); } \
  __FC_INLINE U##_t vcgt##Q##_##S(V##_t a, V##_t b) { return (U##_t)(a > b); } \
  __FC_INLINE U##_t vtst##Q##_##S(V##_t a, V##_t b) { return (U##_t)((a & b) != 0); } \
  __FC_INLINE V##_t vqadd##Q##_##S(V##_t a, V##_t b) { return __builtin_elementwise_add_sat(a,b); } \
  __FC_INLINE V##_t vqsub##Q##_##S(V##_t a, V##_t b) { return __builtin_elementwise_sub_sat(a,b); }

#define __FC_BOTH(T, D, V, N, M, S) \
  __FC_INT(T, D, D, 8, N, , S) \
  __FC_INT(T, V, V, 16, M, q, S)
__FC_BOTH(uint8, uint8x8, uint8x16, 8, 16, u8)
__FC_BOTH(uint16, uint16x4, uint16x8, 4, 8, u16)
__FC_BOTH(uint32, uint32x2, uint32x4, 2, 4, u32)
__FC_BOTH(uint64, uint64x1, uint64x2, 1, 2, u64)
__FC_INT(int8, int8x8, uint8x8, 8, 8, , s8)
__FC_INT(int8, int8x16, uint8x16, 16, 16, q, s8)
__FC_INT(int16, int16x4, uint16x4, 8, 4, , s16)
__FC_INT(int16, int16x8, uint16x8, 16, 8, q, s16)
__FC_INT(int32, int32x2, uint32x2, 8, 2, , s32)
__FC_INT(int32, int32x4, uint32x4, 16, 4, q, s32)
__FC_INT(int64, int64x1, uint64x1, 8, 1, , s64)
__FC_INT(int64, int64x2, uint64x2, 16, 2, q, s64)
__FC_TYPE(float32, float32x2, 8, 2, , f32)
__FC_TYPE(float32, float32x4, 16, 4, q, f32)
__FC_TYPE(float64, float64x1, 8, 1, , f64)
__FC_TYPE(float64, float64x2, 16, 2, q, f64)
#undef __FC_BOTH
#undef __FC_INT
#undef __FC_TYPE
#undef __FC_REP1
#undef __FC_REP2
#undef __FC_REP4
#undef __FC_REP8
#undef __FC_REP16

#define __FC_POSITIVE(Q, S, V, U) __FC_INLINE U vcgtz##Q##_##S(V a) { return (U)(a > 0); }
__FC_POSITIVE(, s8, int8x8_t, uint8x8_t)
__FC_POSITIVE(q, s8, int8x16_t, uint8x16_t)
__FC_POSITIVE(, s16, int16x4_t, uint16x4_t)
__FC_POSITIVE(q, s16, int16x8_t, uint16x8_t)
__FC_POSITIVE(, s32, int32x2_t, uint32x2_t)
__FC_POSITIVE(q, s32, int32x4_t, uint32x4_t)
__FC_POSITIVE(, s64, int64x1_t, uint64x1_t)
__FC_POSITIVE(q, s64, int64x2_t, uint64x2_t)
#undef __FC_POSITIVE

#define __FC_WIDE(V, W, S, T) \
  __FC_INLINE V vmaxq_##S(V a, V b) { return __builtin_elementwise_max(a, b); } \
  __FC_INLINE V vminq_##S(V a, V b) { return __builtin_elementwise_min(a, b); } \
  __FC_INLINE T vaddvq_##S(V a) { return __builtin_reduce_add(a); } \
  __FC_INLINE W vpaddlq_##S(V x) { return __builtin_forge_neon_pairwise_long(x, W); } \
  __FC_INLINE W vpadalq_##S(W a, V b) { return a + vpaddlq_##S(b); }
__FC_WIDE(uint8x16_t, uint16x8_t, u8, uint8_t)
__FC_WIDE(int8x16_t, int16x8_t, s8, int8_t)
__FC_WIDE(uint16x8_t, uint32x4_t, u16, uint16_t)
__FC_WIDE(int16x8_t, int32x4_t, s16, int16_t)
__FC_WIDE(uint32x4_t, uint64x2_t, u32, uint32_t)
__FC_WIDE(int32x4_t, int64x2_t, s32, int32_t)
#undef __FC_WIDE

#define __FC_CAST(T, S, D, V) \
  __FC_INLINE T vreinterpretq_##D##_##V(S x) { return (T)x; }
__FC_CAST(uint8x16_t, uint16x8_t, u8, u16)
__FC_CAST(uint8x16_t, uint32x4_t, u8, u32)
__FC_CAST(uint8x16_t, uint64x2_t, u8, u64)
__FC_CAST(uint16x8_t, uint8x16_t, u16, u8)
__FC_CAST(uint16x8_t, int16x8_t, u16, s16)
__FC_CAST(int16x8_t, uint16x8_t, s16, u16)
__FC_CAST(uint32x4_t, uint8x16_t, u32, u8)
__FC_CAST(uint64x2_t, uint8x16_t, u64, u8)
__FC_CAST(uint64x2_t, uint16x8_t, u64, u16)
#undef __FC_CAST
__FC_INLINE uint64x1_t vreinterpret_u64_u8(uint8x8_t x) { return (uint64x1_t)x; }

#define __FC_HALVES(S, D, V, W, LOW, HIGH, JOIN) \
  __FC_INLINE D vget_low_##S(V x) { return __builtin_shufflevector(x, x, LOW); } \
  __FC_INLINE D vget_high_##S(V x) { return __builtin_shufflevector(x, x, HIGH); } \
  __FC_INLINE V vcombine_##S(D a, D b) { return __builtin_shufflevector(a, b, JOIN); } \
  __FC_INLINE W vmovl_##S(D x) { return __builtin_convertvector(x, W); } \
  __FC_INLINE W vaddw_##S(W a, D b) { return a + vmovl_##S(b); } \
  __FC_INLINE W vmlal_##S(W a, D b, D c) { return a + vmovl_##S(b) * vmovl_##S(c); } \
  __FC_INLINE W vmlal_high_##S(W a, V b, V c) { \
    return vmlal_##S(a, vget_high_##S(b), vget_high_##S(c)); \
  }
#define __FC_0_3 0,1,2,3
#define __FC_4_7 4,5,6,7
#define __FC_0_7 __FC_0_3,__FC_4_7
#define __FC_8_15 8,9,10,11,12,13,14,15
#define __FC_0_15 __FC_0_7,__FC_8_15
__FC_HALVES(u8, uint8x8_t, uint8x16_t, uint16x8_t, __FC_0_7, __FC_8_15, __FC_0_15)
__FC_HALVES(s8, int8x8_t, int8x16_t, int16x8_t, __FC_0_7, __FC_8_15, __FC_0_15)
__FC_HALVES(u16, uint16x4_t, uint16x8_t, uint32x4_t, __FC_0_3, __FC_4_7, __FC_0_7)
__FC_HALVES(s16, int16x4_t, int16x8_t, int32x4_t, __FC_0_3, __FC_4_7, __FC_0_7)
#undef __FC_0_3
#undef __FC_4_7
#undef __FC_0_7
#undef __FC_8_15
#undef __FC_0_15
#undef __FC_HALVES

__FC_INLINE uint8x16_t vqtbl1q_u8(uint8x16_t t, uint8x16_t i) {
  return __builtin_forge_neon_tbl1(t, i);
}
__FC_INLINE uint8x16_t vqtbl2q_u8(uint8x16x2_t t, uint8x16_t i) {
  return __builtin_forge_neon_tbl2(t.val[0], t.val[1], i);
}

__FC_INLINE uint8x16_t vuzp1q_u8(uint8x16_t a, uint8x16_t b) {
  return __builtin_shufflevector(a,b,0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
}
__FC_INLINE uint8x16_t vuzp2q_u8(uint8x16_t a, uint8x16_t b) {
  return __builtin_shufflevector(a,b,1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31);
}
__FC_INLINE uint16x8_t vuzp1q_u16(uint16x8_t a, uint16x8_t b) {
  return __builtin_shufflevector(a,b,0,2,4,6,8,10,12,14);
}
__FC_INLINE uint16x8_t vuzp2q_u16(uint16x8_t a, uint16x8_t b) {
  return __builtin_shufflevector(a,b,1,3,5,7,9,11,13,15);
}
__FC_INLINE uint16x8x2_t vld2q_u16(const uint16_t *p) {
  uint16x8_t a = vld1q_u16(p), b = vld1q_u16(p+8);
  return (uint16x8x2_t){{vuzp1q_u16(a,b),vuzp2q_u16(a,b)}};
}
__FC_INLINE uint8x16x4_t vld4q_u8(const uint8_t *p) {
  uint8x16_t a = vld1q_u8(p), b = vld1q_u8(p+16);
  uint8x16_t c = vld1q_u8(p+32), d = vld1q_u8(p+48);
  uint8x16_t even0 = vuzp1q_u8(a,b), even1 = vuzp1q_u8(c,d);
  uint8x16_t odd0 = vuzp2q_u8(a,b), odd1 = vuzp2q_u8(c,d);
  return (uint8x16x4_t){{vuzp1q_u8(even0,even1),vuzp1q_u8(odd0,odd1),
                          vuzp2q_u8(even0,even1),vuzp2q_u8(odd0,odd1)}};
}

#define vgetq_lane_u8(x,i) __builtin_forge_neon_lane((x),(i))
#define vgetq_lane_u16(x,i) __builtin_forge_neon_lane((x),(i))
#define vgetq_lane_u32(x,i) __builtin_forge_neon_lane((x),(i))
#define vgetq_lane_u64(x,i) __builtin_forge_neon_lane((x),(i))
#define vget_lane_u64(x,i) __builtin_forge_neon_lane((x),(i))
#define vshrn_n_u16(x,n) \
  __builtin_convertvector((x) >> __builtin_forge_neon_check((n),1,8), uint8x8_t)
#define __FC_EXT8(n) (n),(n)+1,(n)+2,(n)+3,(n)+4,(n)+5,(n)+6,(n)+7
#define vextq_u16(a,b,n) \
  __builtin_shufflevector((a),(b),__FC_EXT8(__builtin_forge_neon_check((n),0,7)))
#define vextq_u8(a,b,n) \
  __builtin_shufflevector((a),(b),__FC_EXT8(__builtin_forge_neon_check((n),0,15)),__FC_EXT8((n)+8))

__FC_INLINE uint8x8_t __fc_sli_u8(uint8x8_t a, uint8x8_t b, uint8_t n) {
  return (a & (uint8_t)((1u << n) - 1)) | (b << n);
}
__FC_INLINE uint8x16_t __fc_sriq_u8(uint8x16_t a, uint8x16_t b, uint8_t n) {
  if (n == 8) return a;
  return (a & (uint8_t)(255u << (8-n))) | (b >> n);
}
__FC_INLINE uint32x4_t __fc_qshlq_u32(uint32x4_t a, uint32_t n) {
  return (a << n) | (uint32x4_t)(a > (UINT32_MAX >> n));
}
#define vsli_n_u8(a,b,n) __fc_sli_u8((a),(b),__builtin_forge_neon_check((n),0,7))
#define vsriq_n_u8(a,b,n) __fc_sriq_u8((a),(b),__builtin_forge_neon_check((n),1,8))
#define vqshlq_n_u32(a,n) __fc_qshlq_u32((a),__builtin_forge_neon_check((n),0,31))
#undef __FC_INLINE
