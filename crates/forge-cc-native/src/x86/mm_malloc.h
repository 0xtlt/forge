#pragma once
#include <stdlib.h>
extern int posix_memalign(void **, unsigned long, unsigned long);
static __inline__ void *_mm_malloc(unsigned long size, unsigned long align) {
    void *p;
    if (align < sizeof(void *)) align = sizeof(void *);
    return posix_memalign(&p, align, size) ? (void *)0 : p;
}
static __inline__ void _mm_free(void *p) { free(p); }
