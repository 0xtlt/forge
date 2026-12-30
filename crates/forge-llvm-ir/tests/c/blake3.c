// BLAKE3's C code, from the source directory of its crate: `IMPL` is one
// implementation, whose functions end in `SUF`. `run` leaves what they
// compute in `out`, the same for every implementation.
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include IMPL

#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#ifndef STEP
#define STEP 1
#endif

unsigned char out[65536];
int used;

void run(void) {
    static uint8_t in[17 * 1024];
    uint32_t s = 1, key[8];
    for (unsigned i = 0; i < sizeof in; i++) { s = s * 1103515245 + 12345; in[i] = s >> 16; }
    memcpy(key, in + 100, sizeof key);
    for (int n = STEP; n <= 32; n += n < 8 || STEP > 1 ? STEP : 5) {
        const uint8_t *inputs[32];
        for (int i = 0; i < n; i++) inputs[i] = in + 512 * i + i % 7;
        CAT(blake3_hash_many_, SUF)(inputs, n, 1 + n % 3, key, 0xfffffffeu, n & 1 || STEP > 1, 3, 1, 2, out + used);
        used += 32 * n;
    }
#ifndef NO_COMPRESS
    for (int len = 0; len <= 64; len += 8) {
        memcpy(out + used, key, 32);
        CAT(blake3_compress_in_place_, SUF)((uint32_t *)(out + used), in + len, len, len * 77777777777ull, 5);
        CAT(blake3_compress_xof_, SUF)(key, in + len, len, len * 77777777777ull, 5, out + used + 32);
        used += 96;
    }
#endif
#ifdef XOF_MANY
    blake3_xof_many_avx512(key, in, 64, 0xfffffff9u, 3, out + used, 31);
    used += 64 * 31;
#elif defined XOF_EACH
    for (int i = 0; i < 31; i++, used += 64) CAT(blake3_compress_xof_, SUF)(key, in, 64, 0xfffffff9ull + i, 3, out + used);
#endif
}

#ifndef NO_MAIN
int main(void) {
    run();
    for (int i = 0; i < used; i++) printf("%02x%s", out[i], i % 32 == 31 ? "\n" : "");
    printf("\n%d\n", used);
}
#endif
