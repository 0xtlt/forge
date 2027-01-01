/* Deterministic work per process, with input supplied at run time. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char data[65536], packed[131072];
static uint32_t a[128][128], b[128][128], c[128][128];

static uint32_t crc32(unsigned seed)
{
    uint32_t v = ~seed;
    for (unsigned r = 0; r < 32; ++r) {
        for (unsigned i = 0; i < sizeof data; ++i) {
            v ^= data[i];
            for (int j = 0; j < 8; ++j)
                v = (v >> 1) ^ ((0u - (v & 1u)) & 0xedb88320u);
        }
    }
    return ~v;
}

static uint32_t matrix(unsigned seed)
{
    for (unsigned i = 0; i < 128; ++i) {
        for (unsigned j = 0; j < 128; ++j) {
            a[i][j] = data[i * 128 + j] + seed;
            b[i][j] = data[j * 128 + i + 37];
        }
    }
    for (unsigned r = 0; r < 12; ++r) {
        for (unsigned i = 0; i < 128; ++i) {
            for (unsigned j = 0; j < 128; ++j) {
                uint32_t x = 0;
                for (unsigned k = 0; k < 128; ++k)
                    x += a[i][k] * b[k][j];
                c[i][j] = x;
            }
        }
        memcpy(a, c, sizeof a);
    }
    for (unsigned i = 0; i < 128; ++i)
        seed = seed * 31 + c[i][i];
    return seed;
}

static uint32_t runs(unsigned seed)
{
    for (unsigned r = 0; r < 128; ++r) {
        data[(seed + r) & 65535] ^= (unsigned char)r;
        unsigned n = 0;
        for (unsigned i = 0; i < sizeof data;) {
            unsigned k = 1;
            while (i + k < sizeof data && k < 255 && data[i] == data[i + k])
                ++k;
            packed[n++] = (unsigned char)k;
            packed[n++] = data[i];
            i += k;
        }
        for (unsigned i = 0; i < n; ++i)
            seed = (seed ^ packed[i]) * 16777619u;
    }
    return seed;
}

int main(int argc, char **argv)
{
    if (argc != 3) return 1;
    unsigned seed = (unsigned)atoi(argv[2]);
    for (unsigned i = 0; i < sizeof data; ++i) {
        if ((i & 3) == 0) seed = seed * 1664525u + 1013904223u;
        data[i] = (unsigned char)(seed >> 24);
    }
    switch (argv[1][0]) {
        case 'c': seed = crc32(seed); break;
        case 'm': seed = matrix(seed); break;
        case 'r': seed = runs(seed); break;
        default: return 2;
    }
    printf("%u\n", seed);
    return 0;
}
