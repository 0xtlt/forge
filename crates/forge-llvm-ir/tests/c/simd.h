// Shared by the programs that use vector intrinsics: prints the bytes of
// every result.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define NOINLINE __attribute__((noinline))

static void dump(const char *tag, const void *p, size_t n) {
    const unsigned char *b = p;
    printf("%s ", tag);
    for (size_t i = 0; i < n; i++) printf("%02x", b[i]);
    printf("\n");
}
#define DUMP(x) do { __typeof__(x) t_ = (x); dump(#x, &t_, sizeof t_); } while (0)

static unsigned char data[1024];

static void fill(uint32_t s) {
    for (size_t i = 0; i < sizeof data; i++) {
        s = s * 1103515245 + 12345;
        data[i] = s >> 16;
        // The bounds of every lane width.
        if (i % 61 > 52) data[i] = i & 32 ? 0xff : 0x80;
    }
}
