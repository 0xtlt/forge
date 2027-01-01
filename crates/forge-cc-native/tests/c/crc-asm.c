#include <stdio.h>
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#define NARROW(op,crc,v) __asm__ volatile(#op " %w0, %w0, %w1" : "+r"(crc) : "r"(v))
#define WIDE(op,crc,v) __asm__ volatile(#op " %w0, %w0, %x1" : "+r"(crc) : "r"(v))
int main(int argc, char **argv) {
    (void)argv;
    unsigned long crc=0xdeadbeef11112222ul, data=0xfedcba9876543210ul+argc;
    unsigned v=(unsigned)data, small=argc;
    for (unsigned i=0;i<513;i++) {
        NARROW(crc32b,crc,v);
        NARROW(crc32h,crc,v);
        NARROW(crc32w,crc,v);
        WIDE(crc32x,crc,data);
        NARROW(crc32cb,small,v);
        NARROW(crc32ch,small,v);
        NARROW(crc32cw,small,v);
        WIDE(crc32cx,small,data);
        data+=crc;
        v^=small;
    }
    printf("%lu %u %lu\n",crc,small,data);
    return 0;
}
#else
int main(void) { return 0; }
#endif
