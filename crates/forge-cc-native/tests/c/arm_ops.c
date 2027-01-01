#include <stdio.h>
#if defined(__aarch64__)
#include <arm_acle.h>
static unsigned flip32(unsigned x) {
    __asm__("rbit %w0, %w1" : "=r"(x) : "r"(x));
    return x;
}
static unsigned long flip64(unsigned long x) {
    __asm__("rbit %0, %1" : "=r"(x) : "r"(x));
    return x;
}
int main(int argc, char **argv) {
    (void)argv;
    unsigned x = flip32((unsigned)argc + 20);
    unsigned long y = flip64((unsigned long)x + 7);
    unsigned a = __crc32b(1,x);
    unsigned b = __crc32h(a,x >> 12);
    unsigned c = __crc32w(b,x);
    unsigned d = __crc32d(c,y);
    unsigned e = __crc32cd(__crc32cw(__crc32ch(__crc32cb(a,b),c),d),y);
    printf("%u %lu %u %u %u %u %u\n", x,y,a,b,c,d,e);
    return 0;
}
#else
int main(void) { return 0; }
#endif
