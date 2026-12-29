#include <arm_neon.h>
#include <stdio.h>
#include <stdint.h>

#if !defined(__ARM_NEON) || !defined(__ARM_NEON__)
#error missing Advanced SIMD target macro
#endif

static uint32_t state = 0x74e19ca;
static unsigned next(void) {
    state = state * 1664525u + 1013904223u;
    return state >> 24;
}

static int calls;
static uint8x16_t once(uint8x16_t x) {
    ++calls;
    return x;
}

int main(void) {
    uint8_t bytes[65];
    uint16_t half[16];
    uint8_t out[17];
    uint32_t sum = 0;
    for (unsigned r = 0; r != 1024; ++r) {
        for (int i = 0; i != 65; ++i) bytes[i] = next();
        for (int i = 0; i != 16; ++i) half[i] = next() * 256 + next();
        uint8x16x4_t channels = vld4q_u8(bytes + 1);
        uint16x8x2_t h = vld2q_u16(half);
        uint8x16x2_t table = {{channels.val[1], channels.val[3]}};
        uint8x16_t idx = vandq_u8(channels.val[0], vdupq_n_u8(63));
        uint8x16_t lookup = vqtbl2q_u8(table, idx);
        uint8x16_t x = vsriq_n_u8(channels.val[2], lookup, 3);
        uint8x16_t y = vceqq_u8(vld1q_u8(bytes + 1), vdupq_n_u8(r));
        uint8x8_t m = vshrn_n_u16(vreinterpretq_u16_u8(y), 4);
        uint8x8_t b = vsli_n_u8(m, vget_high_u8(x), 4);
        sum ^= vget_lane_u64(vreinterpret_u64_u8(b), 0);
        uint16x8_t a = vmaxq_u16(vextq_u16(h.val[0], h.val[1], 3),
                                  vuzp2q_u16(h.val[1], h.val[0]));
        uint16x8_t c = vreinterpretq_u16_s16(vqaddq_s16(
            vreinterpretq_s16_u16(a), vreinterpretq_s16_u16(h.val[0])));
        uint16x8_t d = vbslq_u16(vcgtzq_s16(vreinterpretq_s16_u16(c)),
                        vaddw_u8(a, vget_low_u8(x)), vtstq_u16(a, c));
        uint32x4_t acc = vpadalq_u16(vdupq_n_u32(sum), vpadalq_u8(d, once(x)));
        acc = vmlal_u16(acc, vget_low_u16(c), vget_low_u16(a));
        acc = vmlal_high_u16(acc, c, d);
        sum = (sum << 5) ^ vaddvq_u32(acc) ^ vgetq_lane_u64(vreinterpretq_u64_u16(d), 1);
        uint32x4_t sat = vqshlq_n_u32(vpaddlq_u16(c), 16);
        vst1q_u8(out + 1, vreinterpretq_u8_u32(sat));
        for (int i = 1; i <= 16; ++i) sum = sum * 31 + out[i];
    }
    printf("%u %d\n", sum, calls);
    return calls != 1024;
}
