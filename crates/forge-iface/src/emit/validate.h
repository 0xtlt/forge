#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

// The caller owns the allocation for the duration of this synchronous call.
static inline void fh1_range(const void *p, size_t n, size_t stride, size_t alignment) {
    if (n && (!p || (uintptr_t)p % alignment || n > INTPTR_MAX / stride ||
              (uintptr_t)p > UINTPTR_MAX - n * stride)) abort();
}

static inline void fh1_utf8(const unsigned char *p, size_t n) {
    while (n) {
        unsigned c = *p++;
        --n;
        if (c < 0x80) continue;
        if (c < 0xc2 || c > 0xf4) abort();
        unsigned more = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        if (more > n || (c == 0xe0 && *p < 0xa0) || (c == 0xed && *p >= 0xa0) ||
            (c == 0xf0 && *p < 0x90) || (c == 0xf4 && *p >= 0x90)) abort();
        n -= more;
        while (more--) if ((*p++ & 0xc0) != 0x80) abort();
    }
}

static inline void fh1_disjoint(const void *a, size_t n, const void *b, size_t m) {
    if (n && m && (uintptr_t)a < (uintptr_t)b + m && (uintptr_t)b < (uintptr_t)a + n)
        abort();
}
