#include "cstuff.h"
uint32_t cstuff_hash(const uint8_t *bytes, long n) { uint32_t h = 2166136261u; for (long i = 0; i < n; i++) { h ^= bytes[i]; h *= 16777619u; } return h; }
