#ifndef CSTUFF_H
#define CSTUFF_H
#include <stdint.h>
uint32_t cstuff_hash(const uint8_t *bytes, long n);
static inline int cstuff_twice(int x) { return x * 2; }
#endif
